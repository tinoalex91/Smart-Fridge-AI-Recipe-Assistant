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
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from agent.graph import build_graph
from config.settings import get_settings
from memory.conversation_memory import create_checkpointer, thread_config
from services.recipe_matcher import difficulty_of

PORT = 8765
WEB = Path(__file__).parent / "web"
logger = logging.getLogger(__name__)

# One graph for the whole server, so its in-memory checkpointer keeps every open conversation.
checkpointer = create_checkpointer()
graph = build_graph(checkpointer)

# Recipe photos come from the recipe sites. Everything else must come from this server.
HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: https:; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


async def index(_: Request) -> Response:
    return FileResponse(WEB / "index.html", headers=HEADERS)


def _recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    """The fields a recipe card shows. The page text itself stays on the server."""
    difficulty, is_estimate = difficulty_of(recipe)
    keys = ("title", "url", "site", "image", "calories", "servings", "prep_minutes", "cook_minutes", "ingredients", "has_instructions")
    return {
        **{key: recipe[key] for key in keys}, "total_minutes": recipe["time"]["total_minutes"],
        "difficulty": difficulty, "difficulty_is_estimate": is_estimate,
        **{key: recipe["match"][key] for key in ("matched", "missing", "pantry")},
    }


async def _events(turn: dict[str, Any], thread_id: str) -> AsyncIterator[str]:
    """One JSON object per line: progress, token, error, then the updated state."""
    config = thread_config(thread_id)
    try:
        async for event in graph.astream(turn, config, stream_mode="custom"):
            yield json.dumps(event) + "\n"
        values = (await graph.aget_state(config)).values
        yield json.dumps({
            "type": "state", "awaiting_confirmation": bool(values.get("awaiting_confirmation")),
            "detected": values.get("detected_ingredients") or [],
            "uncertain": values.get("uncertain_ingredients") or [],
            "ingredients": values.get("confirmed_ingredients") or [],
            "recipes": [_recipe(recipe) for recipe in values.get("recommended_recipes") or []],
            "selected_recipe": values.get("selected_recipe") or 0,
        }) + "\n"
    except Exception:
        logger.exception("The turn failed")
        yield json.dumps({"type": "error", "text": "Something went wrong. Please try again."}) + "\n"


def _is_json(request: Request) -> bool:
    """Browsers do not let other websites send this content type here without permission."""
    return request.headers.get("content-type", "").split(";")[0] == "application/json"


async def show_settings(_: Request) -> Response:
    """The active settings, chosen by name so that keys can never be included."""
    settings = get_settings()
    return JSONResponse({
        "provider": settings.model_provider, "text_model": settings.text_model, "vision_model": settings.vision_model,
        "temperature": settings.temperature, "max_output_tokens": settings.max_output_tokens,
        "request_timeout": settings.request_timeout, "max_retries": settings.max_retries,
        "max_image_mb": settings.max_image_mb, "tracing": settings.tracing_enabled and settings.langsmith_api_key is not None,
    }, headers=HEADERS)


async def clear(request: Request) -> Response:
    """Forget one conversation."""
    if not _is_json(request):
        return JSONResponse({"error": "Send JSON."}, status_code=415)
    try:
        thread_id = str((await request.json())["thread_id"])
    except (ValueError, KeyError, TypeError):
        return JSONResponse({"error": "That request was not understood."}, status_code=400)
    await checkpointer.adelete_thread(thread_id)
    return JSONResponse({"cleared": True})


async def chat(request: Request) -> Response:
    if not _is_json(request):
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
    routes=[
        Route("/", index), Route("/api/chat", chat, methods=["POST"]), Route("/api/clear", clear, methods=["POST"]),
        Route("/api/settings", show_settings), Mount("/static", StaticFiles(directory=WEB)),
    ],
    middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])],
)

if __name__ == "__main__":
    print(f"Smart Fridge AI is running at http://localhost:{PORT} (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
