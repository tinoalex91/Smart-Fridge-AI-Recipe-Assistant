from pathlib import Path

import httpx
import pytest
from langchain_core.messages import HumanMessage
from tavily.errors import UsageLimitExceededError

from agent.nodes import refine_request
from agent.state import TurnRequest
from memory.conversation_memory import thread_config
from services.errors import AgentError, classify_error, with_retries
from services.recipe_matcher import conflicts, forbidden_terms, match_ingredients
from services.recipe_search import is_collection, parse_recipe
from tests.conftest import PAGES, Chat, World, page, vision
from tests.test_image_processing import photo

LIST = "Paneer, onion, tomato, capsicum."


async def test_typed_list_gives_cited_recipes(chat: Chat, world: World) -> None:
    state = await chat.send(LIST)
    reply = state["messages"][-1].text
    assert state["available_ingredients"] == ["Paneer", "Onion", "Tomato", "Capsicum"]
    assert [recipe["title"] for recipe in state["recommended_recipes"]][0] == "Paneer Bhurji Recipe"
    assert "[cook.example](https://cook.example/bhurji)" in reply
    assert "You'd still need: cumin" in reply
    assert "Total 30 min" in reply
    assert len(world.queries) == 1


async def test_photo_needs_confirmation_before_recipes(chat: Chat, world: World, tmp_path: Path) -> None:
    world.vision = [vision(("Paneer", 0.95), ("Tomato", 0.9), ("Onion", 0.4))]
    world.requests["What can I cook?"] = TurnRequest(intent="suggest_recipes")
    state = await chat.send("What can I cook?", image=photo(tmp_path / "fridge.jpg"))
    assert state["awaiting_confirmation"] and not world.queries
    assert state["available_ingredients"] == []
    assert "Paneer (Dairy, about 95% sure)" in state["messages"][-1].text

    state = await chat.send("yes")
    assert state["available_ingredients"] == ["Paneer", "Tomato"]
    assert state["recommended_recipes"] and len(world.queries) == 1


async def test_correction_updates_the_detected_list(chat: Chat, world: World, tmp_path: Path) -> None:
    world.vision = [vision(("Paneer", 0.95), ("Milk", 0.9), ("Onion", 0.4))]
    await chat.send(image=photo(tmp_path / "fridge.jpg"))
    text = "No milk, but I do have onion"
    world.requests[text] = TurnRequest(intent="update_inventory", add_ingredients=["onion"], remove_ingredients=["milk"])
    state = await chat.send(text)
    assert state["available_ingredients"] == ["Paneer", "Onion"]


async def test_unclear_photo_asks_for_a_better_one(chat: Chat, world: World, tmp_path: Path) -> None:
    world.vision = [vision(quality="unclear")]
    state = await chat.send(image=photo(tmp_path / "blur.jpg"))
    assert "clearer" in state["messages"][-1].text
    assert not state.get("detected_ingredients") and not world.queries


async def test_unreadable_vision_answer_is_retried_a_limited_number_of_times(chat: Chat, world: World, tmp_path: Path) -> None:
    path = photo(tmp_path / "fridge.jpg")
    malformed = AgentError("malformed_response", "The model returned an unreadable answer.", retryable=True)
    world.vision = [malformed, vision(("Paneer", 0.9))]
    state = await chat.send(image=path, thread="recovers")
    assert state["awaiting_confirmation"] and state["retry_count"] == 1

    world.vision, world.vision_calls = [malformed] * 9, 0
    state = await chat.send(image=path, thread="gives up")
    assert world.vision_calls == 3
    assert "type your ingredients" in state["messages"][-1].text


async def test_search_failure_is_reported_without_sources(chat: Chat, world: World) -> None:
    world.search_error = UsageLimitExceededError("limit")
    world.reply = "Try paneer curry from https://made-up.example/curry today"
    state = await chat.send(LIST)
    reply = state["messages"][-1].text
    assert "can't look up recipes right now" in reply and "without a source" in reply
    assert "made-up.example" not in reply and "[link removed]" in reply
    assert not state.get("recommended_recipes") and len(world.queries) == 1


async def test_poor_results_trigger_one_more_search(chat: Chat, world: World) -> None:
    world.pages = [[page("Beef Stew", "stew", ["beef", "carrot", "stock", "thyme"])], PAGES]
    state = await chat.send(LIST)
    assert state["search_attempts"] == 2 and state["recommended_recipes"]
    assert world.queries[0] != world.queries[1]

    world.pages = [[]]
    state = await chat.send(LIST, thread="nothing")
    assert state["search_attempts"] == 2
    assert "didn't find a recipe" in state["messages"][-1].text


async def test_model_cannot_search_for_unconfirmed_ingredients(chat: Chat, world: World) -> None:
    world.tool_calls = [{"name": "search_recipes", "args": {"ingredients": ["Paneer", "lobster"]}}]
    await chat.send(LIST)
    assert "Paneer" in world.queries[0] and "lobster" not in world.queries[0]


async def test_allergy_filters_recipes_and_persists(chat: Chat, world: World) -> None:
    text = "I have paneer, capsicum and onion and I'm allergic to peanuts"
    world.requests[text] = TurnRequest(intent="suggest_recipes", add_ingredients=["paneer", "capsicum", "onion", "peanuts"])
    state = await chat.send(text)
    assert "Chilli Paneer" not in [recipe["title"] for recipe in state["recommended_recipes"]]
    assert "read labels" in state["messages"][-1].text
    state = await chat.send(LIST)
    assert state["dietary_preferences"] == ["allergic to peanuts"]


async def test_breakfast_request_searches_for_breakfast(chat: Chat, world: World) -> None:
    await chat.send(LIST)
    world.requests["What can I prepare for breakfast?"] = TurnRequest(intent="suggest_recipes")
    await chat.send("What can I prepare for breakfast?")
    assert "breakfast" in world.queries[-1]


async def test_nothing_to_cook_with_asks_for_ingredients(chat: Chat, world: World) -> None:
    world.requests["What can I cook?"] = TurnRequest(intent="suggest_recipes")
    state = await chat.send("What can I cook?")
    assert "don't have any ingredients" in state["messages"][-1].text and not world.queries


async def test_tokens_and_progress_are_streamed(chat: Chat) -> None:
    events = [event async for event in chat.graph.astream(
        {"messages": [HumanMessage(LIST)]}, thread_config("stream"), stream_mode="custom")]
    tokens = [event["text"] for event in events if event["type"] == "token"]
    assert any("Searching" in event["text"] for event in events if event["type"] == "progress")
    assert len(tokens) > 3
    state = await chat.graph.aget_state(thread_config("stream"))
    assert "".join(tokens).strip() == state.values["messages"][-1].text


def test_model_cannot_add_ingredients_the_user_did_not_mention() -> None:
    request = TurnRequest(intent="update_inventory", add_ingredients=["eggs", "butter"])
    assert refine_request(request, "I also have eggs", {}).add_ingredients == ["eggs"]


def test_without_is_an_exclusion_rather_than_a_swap() -> None:
    request = refine_request(
        TurnRequest(intent="substitution", substitute_for="Rice", exclude_ingredients=["Rice"]), "Can I make something without rice?", {})
    assert (request.intent, request.exclude_ingredients, request.remove_ingredients) == ("suggest_recipes", ["rice"], [])


def test_matching_separates_compounds_and_basics() -> None:
    match = match_ingredients(["coconut milk", "ripe tomatoes", "salt"], ["Milk", "Tomato"])
    assert (match.matched, match.missing, match.pantry) == (["Tomato"], ["coconut milk"], ["salt"])


def test_diet_checks_include_compound_names() -> None:
    dairy = forbidden_terms(["dairy-free"], [])
    assert conflicts(["cream cheese"], dairy) and conflicts(["milk powder"], dairy)
    assert not conflicts(["coconut milk", "peanut butter"], dairy)
    assert conflicts(["fish sauce"], forbidden_terms(["vegetarian"], []))
    assert not conflicts(["eggplant"], forbidden_terms(["allergic to eggs"], []))


def test_recipe_details_are_never_filled_in() -> None:
    recipe = parse_recipe("Mystery Dish", "https://cook.example/x", "A lovely dish.")
    assert (recipe.ingredients, recipe.prep_minutes, recipe.servings, recipe.has_instructions) == ([], None, None, False)
    assert is_collection("25 Easy Paneer Recipes") and not is_collection("Paneer Bhurji Recipe")


def test_address_returned_as_title_is_replaced_by_the_page_name() -> None:
    url = "https://cook.example/cooker-paneer-recipe/"
    assert parse_recipe(url, url, "# Cooker Paneer | Quick Sabji\nTasty.").title == "Cooker Paneer"
    assert parse_recipe(url, url, "Tasty.").title == "Cooker paneer recipe"


def test_ingredient_list_cut_off_by_the_search_is_not_used() -> None:
    complete = "## Ingredients\n- paneer\n- onion\n- tomato\n- cumin\n## Instructions\nCook."
    cut_off = complete[: complete.index("- cumin")]
    assert len(parse_recipe("Curry", "https://cook.example/x", complete).ingredients) == 4
    assert parse_recipe("Curry", "https://cook.example/x", cut_off).ingredients == []


def test_sub_headings_are_not_ingredients() -> None:
    raw = "## Ingredients\n- #### Marinade\n- 2 tbs soy sauce\n- 1⁄2 cup onion\n- #### Salsa\n- 1 tomato\n## Directions\nCook."
    assert parse_recipe("Steak", "https://cook.example/x", raw).ingredients == ["soy sauce", "onion", "tomato"]


async def test_only_temporary_failures_are_retried() -> None:
    async def attempts(code: int) -> int:
        count = 0

        async def call() -> None:
            nonlocal count
            count += 1
            request = httpx.Request("GET", "https://api.example")
            raise httpx.HTTPStatusError("error", request=request, response=httpx.Response(code, request=request))

        with pytest.raises(AgentError):
            await with_retries(call, service="Test", timeout=1, retries=2, delay=0)
        return count

    assert [await attempts(code) for code in (400, 401, 402, 404)] == [1, 1, 1, 1]
    assert [await attempts(code) for code in (429, 503)] == [3, 3]


def test_error_messages_do_not_repeat_exception_text() -> None:
    assert "secret" not in classify_error(RuntimeError("key=secret"), "Service").message


async def test_another_recipe_is_not_one_already_shown(chat: Chat, world: World) -> None:
    first = (await chat.send(LIST))["recommended_recipes"]
    fresh = page("Paneer Tikka", "tikka", ["paneer", "onion", "capsicum", "yogurt"])
    world.pages = [[*PAGES, fresh]]
    world.requests["Suggest another recipe"] = TurnRequest(intent="show_recipe")
    state = await chat.send("Suggest another recipe")
    assert len(first) == 3 and [recipe["title"] for recipe in state["recommended_recipes"]] == ["Paneer Tikka"]


async def test_wishes_wait_for_ingredients_and_shape_the_search(chat: Chat, world: World) -> None:
    text = "What high-protein dinner can I make in 20 minutes?"
    world.requests[text] = TurnRequest(intent="suggest_recipes")
    slow = page("Slow Paneer", "slow", ["paneer", "onion", "tomato"])
    quick = page("Quick Paneer", "quick", ["paneer", "onion", "tomato"])
    quick["raw_content"] = quick["raw_content"].replace("Cook Time: 20", "Cook Time: 5")
    world.pages = [[slow, quick]]
    await chat.send(text)
    state = await chat.send(LIST)
    assert "high-protein" in world.queries[0] and "dinner" in world.queries[0] and "under 20 minutes" in world.queries[0]
    assert [recipe["title"] for recipe in state["recommended_recipes"]] == ["Quick Paneer"]


async def test_listed_edits_do_not_need_the_model(chat: Chat, world: World, tmp_path: Path) -> None:
    world.vision = [vision(("Paneer", 0.95), ("Milk", 0.9), ("Bell pepper", 0.5))]
    await chat.send(image=photo(tmp_path / "fridge.jpg"))
    state = await chat.send("Remove: Milk. Add: Bell pepper, Onion.")
    assert state["available_ingredients"] == ["Paneer", "Bell pepper", "Onion"]
    assert not state["awaiting_confirmation"] and world.queries


def test_photo_and_calories_come_from_the_page() -> None:
    raw = ("![Site logo](https://cook.example/logo.png)\n![Paneer curry ingredients](https://cook.example/a.jpg)\n![Paneer curry in a bowl](https://cook.example/curry.jpg)\n"
           "Calories: 320 kcal\n")
    recipe = parse_recipe("Paneer Curry", "https://cook.example/x", raw)
    assert (recipe.image, recipe.calories) == ("https://cook.example/curry.jpg", 320)
