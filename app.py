import os
import logging
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from src.embeddings import get_vector_store
from src.response_router import get_response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("E16_API")

app = FastAPI(title="E16 AI - High-Speed Retrieval API")

# Loaded once at startup
vector_store = get_vector_store()
logger.info("✅ Vector store loaded")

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
    uvicorn.run(app, host='0.0.0.0', port=5000, reload=False)