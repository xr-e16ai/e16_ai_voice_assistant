# E16 AI Conversational RAG Assistant

This project contains the core intelligence layer for E16 AI's cold-calling voice assistant. It uses a Retrieval-Augmented Generation (RAG) system constructed with Python, LangChain, OpenAI, and ChromaDB to parse company documents and serve accurate answers through a Flask API.

## Features
- **Document Ingestion**: Supports `.txt` and `.pdf` inside `knowledge_base/`.
- **Vector Search**: Embeds chunks using `text-embedding-3-small` into a local ChromaDB store.
- **Hallucination Prevention**: Uses a strict prompt instructing GPT-4o to only use context.
- **Conversational Memory**: Maintains chat history to follow up properly using session IDs.

## Installation

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Set up environment variables:
   Rename `.env.example` to `.env` and add your `OPENAI_API_KEY`:
   ```bash
   OPENAI_API_KEY=your-actual-api-key
   ```

3. Ingest documents:
   Place any company PDFs or TXTs in `knowledge_base/`. Run:
   ```bash
   python src/ingest.py
   ```
   This will chunk and create the vector database inside `vector_store/`.

4. Start the Application:
   ```bash
   python app.py
   ```

## Usage
Send a POST request to `/chat` with a JSON payload:

```json
{
  "message": "What XR and AI services does E16 AI provide?",
  "session_id": "client-123"
}
```

## Best Practices & Potential Improvements
- **Chunking Strategy**: We are currently using a `RecursiveCharacterTextSplitter`. If documents have specific structures like markdown headers or tables, a `MarkdownHeaderTextSplitter` might yield better logic separation.
- **Retrieval Accuracy**: To enhance retrieval, consider implementing Multi-Query (expanding the user query) or Contextual Compression to remove irrelevant text from retrieved documents.\n