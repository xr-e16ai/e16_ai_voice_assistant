import os
import shutil
import time
from langchain_community.document_loaders import TextLoader, PyPDFDirectoryLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.embeddings import get_embeddings
from src.utils import get_project_root
from langchain_chroma import Chroma

def ingest_documents():
    print("🚀 Starting Precise Retrieval Ingestion...")
    
    # 1. Setup Paths
    project_root = get_project_root()
    kb_path = os.path.join(project_root, "knowledge_base")
    # UPDATED to vector_store for consistency
    db_path = os.path.join(project_root, "vector_store")

    # 2. CLEAR OLD DATABASE
    if os.path.exists(db_path):
        print(f"  🧹 Cleaning old database...")
        shutil.rmtree(db_path)

    # 3. Load Documents
    docs = []
    
    # Auto-detect all files in KB
    for filename in os.listdir(kb_path):
        filepath = os.path.join(kb_path, filename)
        EXCLUDED_FILES = {"prompts.txt", "lead_qualification_rules.txt", "sales_script.txt"}
        if filename.endswith(".txt") and filename not in EXCLUDED_FILES:
            loader = TextLoader(filepath)
            docs.extend(loader.load())
            print(f"  ✅ Loaded TXT: {filename}")
        elif filename.endswith(".docx"):
            loader = Docx2txtLoader(filepath)
            docs.extend(loader.load())
            print(f"  ✅ Loaded DOCX: {filename}")
        elif filename.endswith(".pdf"):
            # PDFDirectoryLoader will handle these separately or we can do one by one
            pass
    
    # Load PDFs
    pdf_loader = PyPDFDirectoryLoader(kb_path)
    pdf_docs = pdf_loader.load()
    if pdf_docs:
        docs.extend(pdf_docs)
        print(f"  ✅ Loaded {len(pdf_docs)} PDF pages")

    # 4. PRECISE SPLITTING
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=30,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    all_splits = text_splitter.split_documents(docs)
    print(f"  ✂️  Split into {len(all_splits)} precision chunks")

    # 5. Build ChromaDB with Rate-Limit Batching
    print("  📦 Building High-Precision Vector Store (Batching for Rate Limits)...")
    embeddings = get_embeddings()
    
    # Create the vector store with the first batch
    batch_size = 20
    first_batch = all_splits[:batch_size]
    
    vector_store = Chroma.from_documents(
        documents=first_batch,
        embedding=embeddings,
        persist_directory=db_path
    )
    
    # Add subsequent batches with a delay
    for i in range(batch_size, len(all_splits), batch_size):
        batch = all_splits[i : i + batch_size]
        print(f"    ⏳ Processing batch {i//batch_size + 1}... ({i}/{len(all_splits)})")
        vector_store.add_documents(batch)
        time.sleep(15)  # 15 second delay between batches (Safe 80 RPM limit)

    print("✅ Ingestion Complete! Your retrieval is now much more focused.")

if __name__ == "__main__":
    ingest_documents()