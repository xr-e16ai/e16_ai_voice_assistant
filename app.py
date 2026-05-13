import os
import logging
import time
import json
from dotenv import load_dotenv

# 1. LOAD DOTENV FIRST
load_dotenv()

# 2. VECTOR STORE CHECK & AUTO-INGEST
db_path = os.path.join(os.path.dirname(__file__), "vector_store")
if not os.path.exists(db_path) or not os.listdir(db_path):
    print("🚀 Vector store not found — ingesting...")
    try:
        from src.ingest import ingest_documents
        ingest_documents()
    except Exception as e:
        print(f"❌ CRITICAL ERROR: Ingestion failed: {e}")
        os._exit(1)
else:
    print("✅ Vector store detected.")

# 3. LOCAL IMPORTS
from src.embeddings import get_vector_store
from src.response_router import get_response, SESSION_HISTORY # Imported SESSION_HISTORY

# 4. FASTAPI SETUP
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("E16_API")

app = FastAPI(title="E16 AI - Maya Voice Gateway")

# Global Vector Store
vector_store = get_vector_store()
logger.info("✅ Vector store connected")
print("✅ Ready.")

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default_session"

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "vector_store": "loaded",
        "websocket_path": "/llm-websocket/{call_id}",
        "protocol": "retell-custom-llm"
    }

@app.post("/chat")
async def chat(request: ChatRequest):
    start_time = time.perf_counter()
    try:
        res = get_response(request.message, request.session_id, vector_store)
        latency = round(time.perf_counter() - start_time, 3)
        return {
            "response": res["response"],
            "tier": res["tier"],
            "latency_seconds": latency,
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Error in /chat: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal Server Error")

@app.post("/debug/chroma")
async def debug_chroma(request: ChatRequest):
    try:
        results = vector_store.similarity_search_with_score(request.message, k=3)
        return {
            "query": request.message,
            "results": [
                {
                    "distance": float(score),
                    "content_length": len(doc.page_content),
                    "content_preview": doc.page_content[:100],
                    "source": doc.metadata.get("source", "unknown")
                }
                for doc, score in results
            ]
        }
    except Exception as e:
        logger.error(f"Debug error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# 5. RETELL CUSTOM LLM WEBSOCKET
@app.websocket("/llm-websocket/{call_id}")
async def websocket_endpoint(websocket: WebSocket, call_id: str):
    await websocket.accept()
    logger.info(f"☎️ Retell WebSocket connected: {call_id}")

    try:
        while True:
            message = await websocket.receive_text()
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                logger.error("❌ Malformed JSON from Retell")
                continue

            interaction_type = data.get("interaction_type")
            logger.info(f"📩 Interaction: {interaction_type}")

            if interaction_type == "call_details":
                logger.info(f"🆔 Call details received for: {call_id}")
                welcome = {
                    "response_type": "response",
                    "response_id": 0,
                    "content": "Hello! This is Maya calling from E16 AI. Is this a good time to talk about how we help companies with immersive training solutions?",
                    "content_complete": True,
                    "end_call": False
                }
                await websocket.send_text(json.dumps(welcome))
                logger.info("👋 Welcome message sent")

            elif interaction_type == "response_required":
                transcript = data.get("transcript", [])
                response_id = data.get("response_id")
                
                if not transcript:
                    continue
                
                # SEED SESSION HISTORY FROM TRANSCRIPT
                if call_id not in SESSION_HISTORY:
                    SESSION_HISTORY[call_id] = [
                        {"role": entry["role"], "content": entry["content"]}
                        for entry in transcript[:-1] # all but the last one (which we process below)
                        if entry.get("content")
                    ]
                    logger.info(f"🧠 Seeded memory with {len(SESSION_HISTORY[call_id])} past exchanges")

                # Get current message
                last_user_message = transcript[-1].get("content", "").strip()
                if not last_user_message:
                    continue

                logger.info(f"🗣️ User said: {last_user_message}")
                
                res = get_response(last_user_message, call_id, vector_store)
                
                response_msg = {
                    "response_type": "response",
                    "response_id": response_id,
                    "content": res["response"],
                    "content_complete": True,
                    "end_call": False
                }
                
                await websocket.send_text(json.dumps(response_msg))
                logger.info(f"📤 Tier {res['tier']} response sent")

            elif interaction_type == "ping":
                await websocket.send_text(json.dumps({"response_type": "pong"}))

    except WebSocketDisconnect:
        logger.info(f"🔌 Disconnected: {call_id}")
    except Exception as e:
        logger.error(f"❌ WebSocket error: {str(e)}")
    finally:
        logger.info(f"🏁 Session closed: {call_id}")

if __name__ == '__main__':
    import uvicorn
    port = int(os.environ.get("PORT", 5000))
    uvicorn.run(app, host='0.0.0.0', port=port, reload=False)