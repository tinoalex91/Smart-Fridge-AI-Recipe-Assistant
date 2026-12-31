"""Live scenarios. Turns with the same `conversation` run in order on one thread."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IMAGES = Path(__file__).parent / "images"
State = dict[str, Any]
# Each check has a description and a test on the final state and reply.
Check = tuple[str, Callable[[State, str], bool]]


@dataclass(frozen=True)
class Scenario:
    number: int
    conversation: str
    message: str
    checks: tuple[Check, ...]
    image: Path | None = None
    break_search: bool = False


def _names(state: State, key: str) -> str:
    return " ".join(item["name"].lower() for item in state.get(key) or [])


SEARCHED: Check = ("recommends recipes with source links", lambda s, r: bool(s["recommended_recipes"]) and all(x["url"] in r for x in s["recommended_recipes"]))

SCENARIOS = (
    Scenario(1, "photo", "What can I cook with these?", (
        ("sees milk and eggs", lambda s, r: "milk" in _names(s, "detected_ingredients") and "egg" in _names(s, "detected_ingredients")),
        ("waits for confirmation", lambda s, r: s["awaiting_confirmation"] and not s.get("recommended_recipes")),
    ), image=IMAGES / "fridge.jpg"),
    # The photo has no visible paneer, so the user adds it, as they would for anything missed.
    Scenario(1, "photo", "Add paneer, tomato and onion. Remove butter.", (
        ("applies the correction", lambda s, r: "paneer" in _names(s, "confirmed_ingredients") and "butter" not in _names(s, "confirmed_ingredients")),
        SEARCHED,
    )),
    Scenario(2, "typed", "Paneer, onion, tomato, capsicum.", (
        ("uses the typed list", lambda s, r: len(s["available_ingredients"]) == 4), SEARCHED)),
    Scenario(4, "typed", "Give me the second recipe.", (
        ("opens the second suggestion", lambda s, r: s["selected_recipe"] == 2 and s["recommended_recipes"][1]["url"] in r),
        ("does not search again", lambda s, r: s["search_attempts"] == 0))),
    Scenario(5, "typed", "Can I replace paneer with tofu?", (
        ("answers about tofu", lambda s, r: "tofu" in r.lower()),
        ("does not add tofu to the inventory", lambda s, r: "tofu" not in _names(s, "confirmed_ingredients")))),
    Scenario(3, "typed", "What can I prepare for breakfast?", (
        ("searches for breakfast", lambda s, r: s["request"]["meal_type"] == "breakfast" and s["search_attempts"] > 0), SEARCHED)),
    Scenario(6, "blurred", "What's in here?", (
        ("asks for a clearer photo", lambda s, r: "clearer" in r), ("detects nothing", lambda s, r: not s.get("detected_ingredients"))),
        image=IMAGES / "blurred.jpg"),
    Scenario(7, "offline", "Paneer, onion, tomato, capsicum.", (
        ("says live search is unavailable", lambda s, r: "can't look up recipes right now" in r), ("shows no links", lambda s, r: "http" not in r)),
        break_search=True),
)
