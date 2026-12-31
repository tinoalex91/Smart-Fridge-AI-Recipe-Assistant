"""Local web page for the agent: `python web.py`, then open http://localhost:8765."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import uvicorn
from langchain_core.messages import HumanMessage
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from agent.graph import build_graph
from config.settings import get_settings
from memory.conversation_memory import create_checkpointer, thread_config

PORT = 8765
PAGE = Path(__file__).parent / "web" / "index.html"
logger = logging.getLogger(__name__)

# One graph for the whole server, so its in-memory checkpointer keeps every open conversation.
graph = build_graph(create_checkpointer())


async def index(_: Request) -> Response:
    return FileResponse(PAGE, headers={"Cache-Control": "no-store"})


async def _events(turn: dict[str, Any], thread_id: str) -> AsyncIterator[str]:
    """One JSON object per line: progress, token, error, then the updated state."""
    config = thread_config(thread_id)
    try:
        async for event in graph.astream(turn, config, stream_mode="custom"):
            yield json.dumps(event) + "\n"
        values = (await graph.aget_state(config)).values
        yield json.dumps({
            "type": "state", "awaiting_confirmation": bool(values.get("awaiting_confirmation")),
            "ingredients": values.get("available_ingredients") or [],
            "recipes": len(values.get("recommended_recipes") or []),
        }) + "\n"
    except Exception:
        logger.exception("The turn failed")
        yield json.dumps({"type": "error", "text": "Something went wrong. Please try again."}) + "\n"


async def chat(request: Request) -> Response:
    # Browsers do not let other websites send this content type here without permission.
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return JSONResponse({"error": "Send JSON."}, status_code=415)
    # Base64 adds a third to the image size.
    limit = int(get_settings().max_image_mb * 1024 * 1024 * 1.4) + 20_000
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            return JSONResponse({"error": "That image is too large."}, status_code=413)
    try:
        data = json.loads(body)
        thread_id, text, image = str(data["thread_id"]), str(data.get("text") or "").strip()[:2000], data.get("image")
    except (ValueError, KeyError, TypeError, AttributeError):
        return JSONResponse({"error": "That request was not understood."}, status_code=400)
    if not thread_id or not (text or image):
        return JSONResponse({"error": "Send a photo or a message."}, status_code=400)
    content: Any = text
    if image:
        # `input_router` moves an attached image into a file and checks its type and size.
        content = [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": str(image)}}]
    return StreamingResponse(_events({"messages": [HumanMessage(content)]}, thread_id), media_type="application/x-ndjson")


app = Starlette(
    routes=[Route("/", index), Route("/api/chat", chat, methods=["POST"])],
    middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])],
)

if __name__ == "__main__":
    print(f"Smart Fridge AI is running at http://localhost:{PORT} (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
