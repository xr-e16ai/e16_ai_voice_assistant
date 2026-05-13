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
from src.response_router import get_response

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
        "websocket_path": "/llm-websocket",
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

# 5. RETELL CUSTOM LLM WEBSOCKET
@app.websocket("/llm-websocket")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("☎️ Retell WebSocket connected")
    
    current_call_id = None
    
    try:
        while True:
            # Receive message from Retell
            message = await websocket.receive_text()
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                logger.error("❌ Received malformed JSON from Retell")
                continue

            interaction_type = data.get("interaction_type")
            logger.info(f"📩 Interaction received: {interaction_type}")

            if interaction_type == "call_details":
                current_call_id = data.get("call", {}).get("call_id")
                logger.info(f"🆔 Call Started: {current_call_id}")
                # Acknowledge call details (empty response as per protocol)
                continue

            elif interaction_type == "response_required":
                transcript = data.get("transcript", [])
                response_id = data.get("response_id")
                
                if not transcript:
                    continue
                
                # Get last user message
                last_user_message = ""
                for entry in reversed(transcript):
                    if entry.get("role") == "user":
                        last_user_message = entry.get("content", "")
                        break
                
                if not last_user_message:
                    continue

                logger.info(f"🗣️ User said: {last_user_message}")
                
                # Get response from Maya's 3-tier system
                res = get_response(last_user_message, current_call_id or "retell_call", vector_store)
                
                # Send formatted response back to Retell
                response_msg = {
                    "response_type": "response",
                    "response_id": response_id,
                    "content": res["response"],
                    "content_complete": True,
                    "end_call": False
                }
                
                await websocket.send_text(json.dumps(response_msg))
                logger.info(f"📤 Sent Tier {res['tier']} response")

            elif interaction_type == "ping":
                # Handle Retell keepalives if necessary
                await websocket.send_text(json.dumps({"response_type": "pong"}))

    except WebSocketDisconnect:
        logger.info(f"🔌 WebSocket disconnected for call: {current_call_id}")
    except Exception as e:
        logger.error(f"❌ WebSocket error: {str(e)}")
    finally:
        logger.info("🏁 Closing WebSocket session")

if __name__ == '__main__':
    import uvicorn
    port = int(os.environ.get("PORT", 5000))
    uvicorn.run(app, host='0.0.0.0', port=port, reload=False)