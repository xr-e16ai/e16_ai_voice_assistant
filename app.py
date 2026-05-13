import os
import logging
import time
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
        # Crash immediately so Railway shows the error in logs
        os._exit(1)
else:
    print("✅ Vector store detected.")

# 3. LOCAL IMPORTS (Must happen after potential ingestion)
from src.embeddings import get_vector_store
from src.response_router import get_response

# 4. REST OF APP SETUP
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("E16_API")

app = FastAPI(title="E16 AI - High-Speed Retrieval API")

# Loaded once at startup
vector_store = get_vector_store()
logger.info("✅ Vector store successfully connected")
print("✅ Ready.")

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default_session"

@app.get("/health")
async def health():
    return {"status": "ok", "vector_store": "loaded"}

@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Main Retrieval Endpoint.
    Optimized for low-latency factual response.
    """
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

if __name__ == '__main__':
    import uvicorn
    # Use environment port for Railway compatibility
    port = int(os.environ.get("PORT", 5000))
    uvicorn.run(app, host='0.0.0.0', port=port, reload=False)