"""Offline fakes. Tests replace only the model and Tavily calls; the graph itself is real."""

from __future__ import annotations

import os

# Set before the project is imported, so that tests neither trace nor depend on the local `.env`.
os.environ.update(
    LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false", TAVILY_API_KEY="test-key",
    MODEL_PROVIDER="ollama", RETRY_DELAY="0", MAX_RETRIES="2", STREAMING_ENABLED="true",
)

from collections.abc import AsyncIterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent.graph import build_graph
from agent.state import TurnRequest
from memory.conversation_memory import create_checkpointer, thread_config
from models.vision_model import VisionItem, VisionResult
from services.errors import AgentError
from services.uploads import trust_local_path


def page(title: str, slug: str, ingredients: list[str], extra: str = "") -> dict[str, Any]:
    listed = "\n".join(f"- 1 cup {item}" for item in ingredients)
    return {
        "title": title, "url": f"https://cook.example/{slug}",
        "raw_content": f"# {title}\nPrep Time: 10 minutes\nCook Time: 20 minutes\nServings: 2\n{extra}\n"
                       f"## Ingredients\n{listed}\n## Instructions\n1. Cook everything.",
    }


PAGES = [
    page("Paneer Bhurji Recipe", "bhurji", ["paneer", "onion", "tomato", "cumin"]),
    page("Vegetable Pulao", "pulao", ["rice", "onion", "tomato", "capsicum", "cloves"]),
    page("Chilli Paneer", "chilli", ["paneer", "capsicum", "onion", "soy sauce", "peanuts"]),
]


class World:
    """Scripted behaviour of the outside services, plus a record of how they were used."""

    def __init__(self) -> None:
        self.requests: dict[str, TurnRequest] = {}
        self.vision: list[VisionResult | AgentError] = []
        self.pages: list[list[dict[str, Any]]] = [PAGES]
        self.search_error: Exception | None = None
        self.queries: list[str] = []
        self.prompts: list[str] = []
        self.reply = "Here is my suggestion."
        self.tool_calls: list[dict[str, Any]] = []
        self.vision_calls = 0


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    world = World()

    async def call_structured(messages: list[Any], schema: type, **_: Any) -> Any:
        text = messages[-1].content.split("User message:\n")[-1]
        if text not in world.requests:
            raise AgentError("unavailable", "The text model could not be reached.")
        return world.requests[text].model_copy(deep=True)

    async def call_with_tools(*_: Any, **__: Any) -> AIMessage:
        calls = [world.tool_calls.pop(0)] if world.tool_calls else []
        return AIMessage("", tool_calls=[{**call, "id": "model_call"} for call in calls])

    async def stream_text(messages: list[Any], **_: Any) -> AsyncIterator[str]:
        world.prompts.append(messages[-1].content)
        for word in world.reply.split(" "):
            yield word + " "

    async def detect_ingredients(_: Any) -> VisionResult:
        world.vision_calls += 1
        result = world.vision.pop(0)
        if isinstance(result, AgentError):
            raise result
        return result

    class Tavily:
        def __init__(self, **_: Any) -> None: ...

        async def search(self, query: str, **_: Any) -> dict[str, Any]:
            world.queries.append(query)
            if world.search_error:
                raise world.search_error
            return {"results": world.pages.pop(0) if len(world.pages) > 1 else world.pages[0]}

    monkeypatch.setattr("agent.nodes.call_structured", call_structured)
    monkeypatch.setattr("agent.nodes.call_with_tools", call_with_tools)
    monkeypatch.setattr("agent.nodes.stream_text", stream_text)
    monkeypatch.setattr("services.ingredient_extractor.detect_ingredients", detect_ingredients)
    monkeypatch.setattr("services.recipe_search.AsyncTavilyClient", Tavily)
    return world


class Chat:
    def __init__(self) -> None:
        self.graph = build_graph(create_checkpointer())

    async def send(self, text: str = "", image: str | None = None, thread: str = "one") -> dict[str, Any]:
        turn: dict[str, Any] = {"messages": [HumanMessage(text or "(photo uploaded)")]}
        if image:
            turn["image_path"] = trust_local_path(image)
        return await self.graph.ainvoke(turn, thread_config(thread))


@pytest.fixture
def chat(world: World) -> Chat:
    return Chat()


def vision(*items: tuple[str, float], quality: str = "clear", food: bool = True) -> VisionResult:
    return VisionResult(
        image_quality=quality, shows_food=food, ingredients=[VisionItem(name=name, confidence=score) for name, score in items])
