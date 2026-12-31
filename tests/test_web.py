import json

import httpx
import pytest

from services.recipe_matcher import difficulty_of
from tests.conftest import World
from web import app

LIST = "Paneer, onion, tomato, capsicum."


@pytest.fixture
def client(world: World) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost")


async def send(client: httpx.AsyncClient, text: str, thread: str) -> list[dict]:
    response = await client.post("/api/chat", json={"thread_id": thread, "text": text})
    return [json.loads(line) for line in response.text.splitlines()]


async def test_recipes_are_sent_as_text_and_as_card_data(client: httpx.AsyncClient) -> None:
    events = await send(client, LIST, "cards")
    state = events[-1]
    assert [event["type"] for event in events[:1]] == ["progress"] and state["type"] == "state"
    assert any(event.get("part") == "recipes" and "Source:" in event["text"] for event in events)
    recipe = state["recipes"][0]
    assert (recipe["title"], recipe["missing"], recipe["prep_minutes"]) == ("Paneer Bhurji Recipe", ["cumin"], 10)
    assert "content" not in recipe


async def test_clearing_forgets_only_that_conversation(client: httpx.AsyncClient) -> None:
    for thread in ("clear", "keep"):
        await send(client, LIST, thread)
    await client.post("/api/clear", json={"thread_id": "clear"})
    counts = [len((await send(client, "Add: Egg.", thread))[-1]["ingredients"]) for thread in ("clear", "keep")]
    assert counts == [1, 5]


async def test_settings_do_not_include_keys(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/settings")
    assert "test-key" not in response.text and "key" not in response.text.lower()
    assert response.json()["max_retries"] == 2


async def test_page_and_scripts_are_served_but_other_sites_are_refused(client: httpx.AsyncClient) -> None:
    page = await client.get("/")
    assert page.status_code == 200 and "default-src 'self'" in page.headers["content-security-policy"]
    assert (await client.get("/static/js/app.js")).status_code == 200
    assert (await client.get("/static/../.env")).status_code == 404
    for path in ("/api/chat", "/api/clear"):
        assert (await client.post(path, content="{}", headers={"content-type": "text/plain"})).status_code == 415
    assert (await client.get("/", headers={"host": "evil.example"})).status_code == 400


def test_stated_difficulty_is_not_replaced_by_an_estimate() -> None:
    assert difficulty_of({"difficulty": "hard", "ingredients": []}) == ("hard", False)
    assert difficulty_of({"difficulty": None, "ingredients": ["egg"]}) == ("easy", True)
