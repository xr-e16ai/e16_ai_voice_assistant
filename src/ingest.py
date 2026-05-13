import os
import shutil
from langchain_community.document_loaders import TextLoader, PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.embeddings import get_embeddings
from src.utils import get_project_root
from langchain_community.vectorstores import Chroma

KNOWLEDGE_FILES = [
    "company_overview.txt",
    "faq.txt",
    "industries.txt",
    "projects.txt",
    "training.txt",
    "services.txt"
]

def ingest_documents():
    print("🚀 Starting Precise Retrieval Ingestion...")
    
    # 1. Setup Paths
    project_root = get_project_root()
    kb_path = os.path.join(project_root, "knowledge_base")
    db_path = os.path.join(project_root, "chroma_db")

    # 2. CLEAR OLD DATABASE
    if os.path.exists(db_path):
        print(f"  🧹 Cleaning old database...")
        shutil.rmtree(db_path)

    # 3. Load Documents
    docs = []
    for filename in KNOWLEDGE_FILES:
        filepath = os.path.join(kb_path, filename)
        if os.path.exists(filepath):
            loader = TextLoader(filepath)
            docs.extend(loader.load())
            print(f"  ✅ Loaded: {filename}")
    
    # Load PDFs
    pdf_loader = PyPDFDirectoryLoader(kb_path)
    pdf_docs = pdf_loader.load()
    docs.extend(pdf_docs)

    # 4. PRECISE SPLITTING (Targeting bullet points and small sections)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,        # Much smaller chunks for precision
        chunk_overlap=30,      # Small overlap to keep context but prevent bloat
        separators=["\n\n", "\n", ". ", " ", ""] # Split at newlines first!
    )
    all_splits = text_splitter.split_documents(docs)
    print(f"  ✂️  Split into {len(all_splits)} precision chunks")

    # 5. Build ChromaDB
    print("  📦 Building High-Precision Vector Store...")
    Chroma.from_documents(
        documents=all_splits,
        embedding=get_embeddings(),
        persist_directory=db_path
    )
    print("✅ Ingestion Complete! Your retrieval is now much more focused.")

if __name__ == "__main__":
    ingest_documents()