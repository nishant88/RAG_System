import asyncio
import json
import os
from pathlib import Path

import uvicorn

from rag_pipeline import CHAT_MODEL, PDF_PATH, build_answer_chain, get_vector_store, query_rag

INDEX_HTML_PATH = Path(__file__).parent / "static" / "index.html"

_vector_store = None
_answer_chain = None


def get_pipeline():
    """Lazily initialize and reuse the vector store and LLM answer chain."""
    global _vector_store, _answer_chain
    if _vector_store is None:
        _vector_store = get_vector_store()
    if _answer_chain is None:
        _answer_chain = build_answer_chain()
    return _vector_store, _answer_chain


async def read_body(receive):
    """Collect the full HTTP request body from an ASGI receive channel."""
    chunks = []
    while True:
        message = await receive()
        chunks.append(message.get("body", b""))
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


async def send_response(send, status, content_type, body):
    """Send a complete HTTP response over ASGI."""
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", content_type.encode("utf-8")),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def send_json(send, status, payload):
    """Serialize payload as JSON and send an HTTP response."""
    body = json.dumps(payload).encode("utf-8")
    await send_response(send, status, "application/json; charset=utf-8", body)


async def app(scope, receive, send):
    """ASGI entrypoint serving the chat UI and RAG JSON endpoints."""
    if scope["type"] != "http":
        return

    method = scope["method"]
    path = scope["path"]

    if method == "GET" and path == "/":
        html = INDEX_HTML_PATH.read_bytes()
        await send_response(send, 200, "text/html; charset=utf-8", html)
        return

    if method == "GET" and path == "/api/info":
        store, _ = await asyncio.to_thread(get_pipeline)
        await send_json(
            send,
            200,
            {
                "document": os.path.basename(PDF_PATH),
                "chunks": store._collection.count(),
                "model": CHAT_MODEL,
            },
        )
        return

    if method == "POST" and path == "/api/ask":
        try:
            raw = await read_body(receive)
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            await send_json(send, 400, {"error": "Invalid JSON body."})
            return

        question = (data.get("question") or "").strip()
        if not question:
            await send_json(send, 400, {"error": "Question cannot be empty."})
            return

        try:
            store, chain = await asyncio.to_thread(get_pipeline)
            result = await asyncio.to_thread(query_rag, question, store, chain)
            await send_json(send, 200, result)
        except Exception as exc:
            await send_json(send, 500, {"error": str(exc)})
        return

    await send_json(send, 404, {"error": "Not found"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8500))
    uvicorn.run(app, host="127.0.0.1", port=port)
