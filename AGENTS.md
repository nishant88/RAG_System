# Workspace Rules — Simple, Fast, Reliable, Secure

## Security (Strict)
- Never print, log, commit, or expose secrets from `.env`, API keys, or database credentials.
- Never stage `.env`, `venv/`, or `chroma_db/` in Git; verify `git status` before every commit.
- Never bypass sandbox checks, access controls, or permissions; use read-only queries by default when inspecting databases.
- Validate all user inputs and file paths before reading, writing, or indexing into Chroma.

## Reliability & Speed
- Always run Python using `./venv/bin/python` (never global system Python) and verify syntax (`py_compile`) or targeted tests after edits.
- Keep dependencies and plugins minimal—prefer standard library or already-installed packages (`SQLAlchemy`, `uvicorn`, `pypdf`, `chromadb`) over heavy additions.
- Avoid duplicate logic: keep shared RAG logic in `rag_pipeline.py` and keep CLI (`rag_app.py`) and web (`web_app.py`) layers thin.
