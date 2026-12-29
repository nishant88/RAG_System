# RAG System

A Retrieval-Augmented Generation (RAG) application built with **LangChain**, **ChromaDB**, and **Google Gemini** (`gemini-embedding-001` + `gemini-3.5-flash-lite`), featuring both an interactive terminal CLI and a browser-based chat UI.

## Features

- **Shared RAG Pipeline (`rag_pipeline.py`):** Loads PDF documents, splits text into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`), embeds them with `gemini-embedding-001`, and persists vectors in `./chroma_db` (skipping re-indexing when the collection is already populated).
- **Browser Chat UI (`web_app.py` + `static/index.html`):** Lightweight `uvicorn` ASGI server with starter prompt chips, live document/chunk status, and expandable retrieved page/chunk citations under each answer.
- **Terminal CLI (`rag_app.py`):** Interactive command-line Q&A loop for quick local queries.

## Project Structure

```text
my-rag-project/
├── data/
│   └── TechCorp_Official_Employee_Handbook.pdf
├── static/
│   └── index.html          # Browser chat UI
├── rag_pipeline.py         # Shared PDF loading, Chroma store, and Gemini RAG chain
├── rag_app.py              # Interactive CLI entrypoint
├── web_app.py              # Uvicorn ASGI web server (default port 8500)
├── .env                    # Local secrets (gitignored)
├── .gitignore
├── AGENTS.md               # Workspace coding & security rules
└── chroma_db/              # Persisted local vector store (gitignored)
```

## Setup

1. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install the required packages:**
   ```bash
   ./venv/bin/pip install python-dotenv pypdf chromadb langchain langchain-community langchain-text-splitters langchain-google-genai uvicorn
   ```

3. **Configure your API key in `.env`:**
   ```env
   GOOGLE_API_KEY=your_google_api_key_here
   ```
   > Never commit `.env` or API keys to Git. `.env`, `venv/`, and `chroma_db/` are excluded in `.gitignore`.

## Usage

### Option 1: Web Chat UI (Recommended)

Start the local web server:
```bash
./venv/bin/python web_app.py
```
Then open **http://127.0.0.1:8500** in your browser. *(Set `PORT=8080 ./venv/bin/python web_app.py` if you want to use a different port.)*

### Option 2: Terminal CLI

Run the interactive terminal loop:
```bash
./venv/bin/python rag_app.py
```
Type your questions at the `Ask a question:` prompt, and type `exit` to quit.

## API Endpoints (`web_app.py`)

- `GET /` — Serves the web chat interface (`static/index.html`)
- `GET /api/info` — Returns the active document name, indexed chunk count, and model name
- `POST /api/ask` — Accepts `{"question": "..."}` and returns `{"answer": "...", "sources": [...]}`
