import os
import logging
from typing import List
from langchain_core.embeddings import Embeddings
from google import genai
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("Embeddings")

class GeminiGenAIEmbeddings(Embeddings):
    def __init__(self, model: str = "models/gemini-embedding-2", api_key: str = None):
        self.model = model
        self.client = genai.Client(api_key=api_key)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        response = self.client.models.embed_content(
            model=self.model,
            contents=[{"parts": [{"text": t}]} for t in texts],
        )
        return [e.values for e in response.embeddings]

    def embed_query(self, text: str) -> List[float]:
        response = self.client.models.embed_content(
            model=self.model,
            contents=text,
        )
        return response.embeddings[0].values

def get_embeddings():
    api_key = os.getenv("GOOGLE_API_KEY")
    return GeminiGenAIEmbeddings(
        model="models/gemini-embedding-2",
        api_key=api_key
    )

def get_vector_store():
    persist_directory = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "vector_store"
    )
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=get_embeddings()
    )