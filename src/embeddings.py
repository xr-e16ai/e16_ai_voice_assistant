import os
import logging
from typing import List
from langchain_core.embeddings import Embeddings
from google import genai
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

# Hard-load the .env file immediately
load_dotenv()

logger = logging.getLogger("Embeddings")

class GeminiGenAIEmbeddings(Embeddings):
    """Custom wrapper for the new Google GenAI SDK to replace the deprecated langchain-google-genai package."""
    def __init__(self, model: str = "models/gemini-embedding-001", api_key: str = None):
        self.model = model
        self.client = genai.Client(api_key=api_key)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        response = self.client.models.embed_content(
            model=self.model,
            contents=texts,
        )
        return [e.values for e in response.embeddings]

    def embed_query(self, text: str) -> List[float]:
        response = self.client.models.embed_content(
            model=self.model,
            contents=text,
        )
        return response.embeddings[0].values

class ResilientEmbeddings:
    """Wrapper that falls back to local embeddings if Google API fails during execution."""
    def __init__(self, google_embeddings, local_embeddings):
        self.google = google_embeddings
        self.local = local_embeddings
        self.use_local = False

    def embed_documents(self, texts):
        if not self.use_local:
            try:
                return self.google.embed_documents(texts)
            except Exception as e:
                logger.error(f"❌ Gemini embed_documents failed: {e}. Switching to LOCAL.")
                self.use_local = True
        return self.local.embed_documents(texts)

    def embed_query(self, text):
        if not self.use_local:
            try:
                return self.google.embed_query(text)
            except Exception as e:
                logger.error(f"❌ Gemini embed_query failed: {e}. Switching to LOCAL.")
                self.use_local = True
        return self.local.embed_query(text)

def get_embeddings():
    """Get Gemini Embeddings with a Local Fallback for free-tier reliability."""
    api_key = os.getenv("GOOGLE_API_KEY")
    local_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    if not api_key or "YOUR_API_KEY" in api_key:
        return local_model

    google_model = GeminiGenAIEmbeddings(
        model="models/gemini-embedding-001",
        api_key=api_key
    )
    
    return ResilientEmbeddings(google_model, local_model)

def get_vector_store():
    # UPDATED to vector_store for consistency
    persist_directory = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vector_store")
    
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=get_embeddings()
    )
