import os
import logging
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

# Hard-load the .env file immediately
load_dotenv()

def get_embeddings():
    api_key = os.getenv("GOOGLE_API_KEY")
    
    if not api_key:
        raise ValueError("CRITICAL: GOOGLE_API_KEY not found in .env file. Please check your .env file.")

    # Force the environment variable to be present for the internal Google SDK
    os.environ["GOOGLE_API_KEY"] = api_key
    
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

def get_vector_store():
    persist_directory = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
    
    # We use get_embeddings() here to ensure the API key is forced into the environment
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=get_embeddings()
    )
