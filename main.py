"""Command line interface: `chat` (default), `ask` for one message, and `doctor` for setup checks."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shlex
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph

from agent.graph import build_graph
from config.settings import configure_tracing, get_settings
from memory.conversation_memory import create_checkpointer, new_thread_id, thread_config
from services.uploads import trust_local_path

HELP = """Type a message, or use:
  /image PATH [message]   analyse a photo (JPG, PNG or WEBP)
  /inventory              show the stored inventory as JSON
  /new                    start a new conversation
  /quit                   leave"""


async def run_turn(graph: CompiledStateGraph, thread_id: str, text: str, image_path: str | None = None) -> None:
    """Send only what is new; the checkpointer supplies the rest of the state."""
    turn: dict[str, Any] = {"messages": [HumanMessage(text or "(photo uploaded)")]}
    if image_path:
        turn["image_path"] = trust_local_path(image_path)
    async for event in graph.astream(turn, thread_config(thread_id), stream_mode="custom"):
        if event["type"] == "progress":
            print(f"\033[2m{event['text']}\033[0m", flush=True)
        else:
            print(event["text"], end="", flush=True)
    print("\n")


async def show_inventory(graph: CompiledStateGraph, thread_id: str) -> None:
    values = (await graph.aget_state(thread_config(thread_id))).values
    keys = ("detected_ingredients", "uncertain_ingredients", "confirmed_ingredients", "dietary_preferences")
    print(json.dumps({key: values.get(key) or [] for key in keys}, indent=2, ensure_ascii=False))


async def chat() -> None:
    graph = build_graph(create_checkpointer())
    thread_id = new_thread_id()
    print("Smart Fridge AI\n" + HELP + "\n")
    while True:
        try:
            line = (await asyncio.to_thread(input, "You: ")).strip()
        except EOFError:
            return
        command, _, rest = line.partition(" ")
        if command in ("/quit", "/exit"):
            return
        if not line:
            continue
        if command == "/new":
            thread_id = new_thread_id()
            print("Started a new conversation.\n")
        elif command == "/inventory":
            await show_inventory(graph, thread_id)
        elif command == "/image":
            try:
                parts = shlex.split(rest)
            except ValueError:
                parts = []
            if parts:
                await run_turn(graph, thread_id, " ".join(parts[1:]), parts[0])
            else:
                print('Usage: /image "path/to/photo.jpg" [message]\n')
        elif command.startswith("/") and "/" not in command[1:]:
            print(HELP + "\n")
        else:
            await run_turn(graph, thread_id, line)


def _get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def doctor() -> bool:
    """Check configuration and model availability without using any paid credits."""
    settings = get_settings()
    checks: list[tuple[bool, str]] = []
    names = {settings.text_model, settings.vision_model}
    try:
        if settings.model_provider == "ollama":
            installed = {model["name"]: model for model in _get_json(f"{settings.ollama_base_url}/api/tags")["models"]}
            for name in sorted(names):
                checks.append((name in installed, f"Ollama model {name}" + ("" if name in installed else f": run `ollama pull {name}`")))
            sees = "vision" in installed.get(settings.vision_model, {}).get("capabilities", [])
            checks.append((sees, f"{settings.vision_model} accepts images"))
        else:
            checks.append((settings.hf_token is not None, "HF_TOKEN is set (hosted calls also need purchased credits or PRO)"))
            catalogue = {model["id"]: model for model in _get_json("https://router.huggingface.co/v1/models")["data"]}
            for name in sorted(names):
                live = [p["provider"] for p in catalogue.get(name, {}).get("providers", []) if p.get("status") == "live"]
                checks.append((bool(live), f"{name} is served by: {', '.join(live) or 'no provider'}"))
            inputs = catalogue.get(settings.vision_model, {}).get("architecture", {}).get("input_modalities", [])
            checks.append(("image" in inputs, f"{settings.vision_model} accepts images"))
    except (urllib.error.URLError, OSError) as error:
        checks.append((False, f"Could not reach {settings.model_provider}: {type(error).__name__}"))
    checks.append((settings.tavily_api_key is not None, "TAVILY_API_KEY is set"))
    tracing = configure_tracing(settings)
    print(f"Provider: {settings.model_provider}")
    for passed, text in checks:
        print(f"[{'ok' if passed else 'FAIL'}] {text}")
    print(f"[{'ok' if tracing else 'off'}] LangSmith tracing" + (f" to project {settings.langsmith_project}" if tracing else ""))
    return all(passed for passed, _ in checks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("chat", help="interactive conversation (default)")
    commands.add_parser("doctor", help="check setup")
    ask = commands.add_parser("ask", help="send one message and exit")
    ask.add_argument("message", nargs="?", default="")
    ask.add_argument("--image", type=Path)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if arguments.command == "doctor":
        return 0 if doctor() else 1
    try:
        if arguments.command == "ask":
            graph = build_graph(create_checkpointer())
            asyncio.run(run_turn(graph, new_thread_id(), arguments.message, str(arguments.image) if arguments.image else None))
        else:
            asyncio.run(chat())
    except KeyboardInterrupt:
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
