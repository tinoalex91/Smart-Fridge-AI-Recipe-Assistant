"""Graph nodes. Each takes the state and returns only the fields it changes."""

from __future__ import annotations

import asyncio
import base64
import binascii
import re
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from agent.state import AgentState, MessageReading, TurnRequest
from agent.tools import (
    PLANNER_TOOLS, analyse_fridge_image, calculate_ingredient_match, calculate_recipe_time,
    search_recipes, suggest_substitutions,
)
from config.settings import get_settings
from memory.conversation_memory import recent_history
from models.llm import call_structured, call_with_tools, stream_text
from prompts.system_prompt import INTERPRET_PROMPT, PLANNER_PROMPT, STYLE_RULES, SYSTEM_PROMPT
from services.errors import AgentError, classify_error
from services.ingredient_extractor import Ingredient, normalise, user_ingredient
from services.recipe_matcher import conflicts, difficulty_of, forbidden_terms, mentions
from services.uploads import discard_upload, is_allowed, save_upload

Update = dict[str, Any]

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
MIN_COVERAGE = 0.25


def _progress(text: str) -> None:
    get_stream_writer()({"type": "progress", "text": text})


def _failure(error: AgentError, step: str) -> Update:
    return {
        "current_step": step, "error_kind": error.kind,
        "error_message": error.message, "error_retryable": error.retryable,
    }


# --- input_router ---------------------------------------------------------------------------------


def _save_inline_image(message: BaseMessage) -> tuple[str | None, BaseMessage]:
    """Move an image attached to a chat message (as Studio does) into a file.

    The message keeps its id, so `add_messages` replaces the original and checkpoints stay small.
    """
    if isinstance(message.content, str):
        return None, message
    for block in message.content:
        if not isinstance(block, dict) or block.get("type") not in ("image", "image_url"):
            continue
        source = block.get("image_url")
        url = source.get("url", "") if isinstance(source, dict) else source or ""
        encoded = block.get("base64") or block.get("data") or (url.partition("base64,")[2])
        mime = block.get("mime_type") or url.partition(";")[0].removeprefix("data:")
        suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(mime)
        if not encoded or suffix is None or len(encoded) > get_settings().max_image_mb * 1.4 * 1024 * 1024:
            raise AgentError("invalid_image", "Please attach a JPG, PNG or WEBP image within the size limit.")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise AgentError("invalid_image", "That attachment isn't a readable image.") from error
        return save_upload(data, suffix), HumanMessage(message.text or "(photo uploaded)", id=message.id)
    return None, message


def _said_by_user(names: list[str], text: str) -> list[str]:
    """Keep only names whose words occur in the message, so the model cannot add ingredients."""
    spoken = normalise(text)
    return [name for name in names if normalise(name) and mentions(spoken, name) or normalise(name) in spoken.split()]


def _recipe_number(text: str, recipes: list[dict[str, Any]]) -> int:
    lowered = text.lower()
    found = re.search(r"\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th)\b", lowered)
    if found:
        return ORDINALS[found.group(1)]
    numbered = re.search(r"\b(?:recipe|option|number|no\.?|#)\s*(\d)\b", lowered)
    if numbered:
        return int(numbered.group(1))
    for index, recipe in enumerate(recipes, 1):
        if normalise(recipe["title"]) in normalise(text):
            return index
    return 0


def _stated_diets(lowered: str) -> list[str]:
    """Find diets and allergies by rule, because a missed allergy could cause harm."""
    found = re.findall(r"\b(non[- ]vegetarian|vegetarian|vegan|eggless|(?:gluten|dairy|nut|lactose|egg|soy)[- ]free)\b", lowered)
    diets = [diet for diet in found if not re.search(rf"\b(?:not|isn't|no longer)\s+(?:a\s+)?{diet}", lowered)]
    for foods in re.findall(r"\ballerg(?:ic|y)\s+to\s+([a-z ,]+?)(?=[.!?;]|\bbut\b|\bso\b|\bwhat\b|$)", lowered):
        diets += [f"allergic to {food.strip()}" for food in re.split(r",|\band\b|\bor\b", foods) if food.strip()]
    diets += [f"allergic to {food}" for food in re.findall(r"\b([a-z]+) (?:allergy|intoleran(?:t|ce))\b", lowered)
              if food not in ("an", "food", "any", "no", "have", "my")]
    return diets


def _listed_edit(text: str) -> TurnRequest | None:
    """Read "Remove: milk, butter. Add: paneer." directly. The web page sends edits in this form."""
    found = re.fullmatch(r"(?:Remove:([^.:]{1,600})\.)?\s?(?:Add:([^.:]{1,600})\.)?", text.strip())
    if not text.strip() or not found:
        return None
    removed, added = ([name.strip() for name in (group or "").split(",") if name.strip()][:30] for group in found.groups())
    return TurnRequest(intent="update_inventory", add_ingredients=added, remove_ingredients=removed)


def _wishes(request: TurnRequest, lowered: str) -> None:
    """Record wishes that shape the search but are neither a diet nor an ingredient."""
    request.styles = list(dict.fromkeys(
        re.findall(r"\b(healthy|high[- ]protein|low[- ]carb|low[- ]calorie|spicy|kid[- ]friendly|one[- ]pot|quick)\b", lowered)))
    limit = re.search(r"\b(\d{1,3})\s*-?\s*min(?:ute)?s?\b", lowered)
    if limit and int(limit.group(1)) >= 5:
        request.max_minutes = int(limit.group(1))
        request.styles.append(f"under {request.max_minutes} minutes")
    request.wants_different = bool(re.search(
        r"\b(?:another|different|something else|(?:other|more|new) (?:recipe|idea|option|dish)e?s?)\b", lowered))


def refine_request(request: TurnRequest, text: str, state: AgentState) -> TurnRequest:
    """Correct the model's reading with rules for cases where a wrong guess would be costly."""
    lowered = text.lower().strip()
    recipes = state.get("recommended_recipes") or []
    without = [
        word for word in re.findall(r"\b(?:without|excluding|avoid(?:ing)?)\s+(?:any\s+)?([a-z]+)", lowered)
        if word not in ("the", "a", "buying", "using", "going", "cooking", "it", "that")
    ]
    excluded = [*_said_by_user(request.exclude_ingredients, text), *without]
    request.exclude_ingredients = list({normalise(name): name.lower() for name in excluded}.values())
    ruled_out = {normalise(name) for name in [*request.exclude_ingredients, request.substitute_for]}
    request.remove_ingredients = [
        name for name in _said_by_user(request.remove_ingredients, text) if normalise(name) not in ruled_out
    ]
    ruled_out |= {normalise(name) for name in request.remove_ingredients}
    request.add_ingredients = [
        name for name in _said_by_user(request.add_ingredients, text) if normalise(name) not in ruled_out
    ]
    words = set(re.findall(r"[a-z]+", lowered))
    request.dietary_preferences = [
        diet for diet in request.dietary_preferences if set(re.findall(r"[a-z]{3,}", diet.lower())) & words
    ]
    request.dietary_preferences = list(dict.fromkeys([*_stated_diets(lowered), *request.dietary_preferences]))
    if request.cuisine.lower() not in lowered:
        request.cuisine = ""
    meal = re.search(r"\b(breakfast|lunch|dinner|snack)s?\b", lowered)
    request.meal_type = meal.group(1) if meal else ""  # type: ignore[assignment]

    _wishes(request, lowered)

    swap = re.search(
        r"\b(?:replace|substitute|swap)\s+(?:the\s+)?([a-z ]+?)\s+(?:with|for|by)\b"
        r"|\b(?:substitute|replacement|alternative)s?\s+(?:for|to)\s+(?:the\s+)?([a-z ]+)"
        r"|\binstead of\s+(?:the\s+)?([a-z]+)", lowered,
    )
    number = _recipe_number(text, recipes)
    if swap:
        request.intent = "substitution"
        request.substitute_for = next(group for group in swap.groups() if group).strip()
        request.add_ingredients = []
    elif request.wants_different and recipes and not number:
        request.intent = "suggest_recipes"
    elif number and recipes and request.intent != "general":
        request.intent, request.recipe_number = "show_recipe", number
    elif request.intent == "show_recipe":
        # "Show me the steps" refers to the recipe under discussion.
        request.recipe_number = request.recipe_number or state.get("selected_recipe") or 1
        if not recipes:
            request.intent = "suggest_recipes"
    elif request.intent == "substitution" and request.exclude_ingredients:
        # "Can I make something without rice?" asks for a different dish, not for a swap.
        request.intent, request.substitute_for = "suggest_recipes", ""
    elif request.intent == "substitution" and not request.substitute_for:
        request.intent = "general"
    elif request.intent == "update_inventory" and not state.get("confirmed_ingredients") and not state.get("awaiting_confirmation"):
        # A first list of ingredients on its own is a request for ideas.
        request.intent = "suggest_recipes"
    return request


def _plain_list(text: str) -> TurnRequest | None:
    """Read "Paneer, onion, tomato" directly. Lists containing verbs or negation go to the model."""
    parts = [part.strip(" .") for part in re.split(r",|\band\b|\n", text) if part.strip(" .")]
    has_sentence = re.search(
        r"\?|\b(i|i'm|we|my|no|not|don'?t|without|remove|add|have|make|cook|want|vegan|vegetarian|allerg\w*|yes|yeah|ok|hi|hello|thanks)\b",
        text, re.I)
    if len(parts) >= 2 and not has_sentence and all(len(part.split()) <= 3 for part in parts):
        return TurnRequest(intent="update_inventory", add_ingredients=parts)
    return None


def _fallback_request(text: str) -> TurnRequest:
    """Reading used when the model is unavailable."""
    wants_food = re.search(r"\b(cook|make|recipe|prepare|breakfast|lunch|dinner|snack|eat)\b", text, re.I)
    return TurnRequest(intent="suggest_recipes" if wants_food else "general")


async def _interpret(text: str, state: AgentState) -> TurnRequest:
    if state.get("awaiting_confirmation") and re.fullmatch(
        r"(?:yes|yep|yeah|ok|okay|correct|confirm(?:ed)?|looks? (?:good|right)|that'?s (?:right|correct)|all (?:good|correct)|go ahead)"
        r"(?:[ ,]+(?:please|thanks|that'?s (?:right|correct)|looks? good|go ahead))*[.! ]*", text.strip(), re.I,
    ):
        return TurnRequest(intent="confirm_inventory")
    plain_list = _listed_edit(text) or _plain_list(text)
    if plain_list:
        return refine_request(plain_list, text, state)
    context = "\n".join([
        f"Recorded ingredients: {', '.join(state.get('available_ingredients') or []) or 'none'}",
        "Recipes suggested earlier: "
        + ("; ".join(f"{i}. {r['title']}" for i, r in enumerate(state.get("recommended_recipes") or [], 1)) or "none"),
        f"Waiting for the user to check a detected list: {'yes' if state.get('awaiting_confirmation') else 'no'}",
    ])
    try:
        reading = await call_structured(
            [SystemMessage(INTERPRET_PROMPT), HumanMessage(f"{context}\n\nUser message:\n{text}")],
            MessageReading, run_name="interpret_request",
        )
        request = TurnRequest(**reading.model_dump())
    except AgentError:
        request = _fallback_request(text)
    return refine_request(request, text, state)


async def input_router(state: AgentState, config: RunnableConfig) -> Update:
    """Start a turn: reset per-turn fields, read the message and accept any new photo."""
    update: Update = {
        "conversation_id": str(config.get("configurable", {}).get("thread_id", "")),
        "current_step": "input_router", "scratchpad": [], "observations": [], "tool_rounds": 0,
        "search_attempts": 0, "retry_count": 0, "error_kind": None, "error_message": None,
        "error_retryable": False, "request": TurnRequest().model_dump(), "user_request": "",
    }
    messages = state.get("messages") or []
    # An answered turn ends with an AI message, so a human message at the end is always new.
    latest = messages[-1] if messages and isinstance(messages[-1], HumanMessage) else None
    image_path = state.get("image_path")
    if latest is not None:
        try:
            attached, stored = await asyncio.to_thread(_save_inline_image, latest)
        except AgentError as error:
            return {**update, **_failure(error, "input_router"),
                    "messages": [HumanMessage(latest.text or "(attachment rejected)", id=latest.id)]}
        if attached:
            image_path = attached
            update["messages"] = [stored]
        update["user_request"] = stored.text.strip()
    if image_path and not await asyncio.to_thread(is_allowed, image_path):
        return {**update, "image_path": None, **_failure(
            AgentError("invalid_image", "I can't open that file. Please attach the photo instead."), "input_router")}
    update["image_path"] = image_path
    text = update["user_request"]
    if text and text != "(photo uploaded)":
        _progress("Understanding your message...")
        request = await _interpret(text, state)
        update["request"] = request.model_dump()
        # Saved here because some requests go straight to the reply.
        update["dietary_preferences"] = list(dict.fromkeys(
            [*(state.get("dietary_preferences") or []), *request.dietary_preferences]))
    elif not image_path:
        return {**update, **_failure(
            AgentError("empty_input", "Send me a photo of your fridge or a list of ingredients to begin."), "input_router")}
    return update


# --- image_analyzer -------------------------------------------------------------------------------


async def image_analyzer(state: AgentState) -> Update:
    """Run the vision tool. The photo reference is cleared once it has been dealt with."""
    _progress("Analyzing your photo...")
    try:
        detection = await analyse_fridge_image.ainvoke({"image_path": state["image_path"]})
    except Exception as error:
        return _failure(classify_error(error, "Image analysis"), "image_analyzer")
    await asyncio.to_thread(discard_upload, state["image_path"])
    return {
        "current_step": "image_analyzer", "image_path": None, "awaiting_confirmation": True,
        "detected_ingredients": detection["ingredients"],
        "uncertain_ingredients": detection["uncertain_items"],
        "observations": detection["additional_observations"],
    }


# --- ingredient_validator / ingredient_confirmation -----------------------------------------------


def _merge(current: list[dict[str, Any]], new: list[Ingredient]) -> list[dict[str, Any]]:
    merged = {normalise(item["name"]): item for item in current}
    for item in new:
        merged[normalise(item.name)] = item.model_copy(update={"status": "confirmed"}).model_dump()
    return list(merged.values())


def _with_pending(request: TurnRequest, pending: dict[str, Any] | None) -> TurnRequest:
    """Fill gaps in a new request from one that was waiting for ingredients."""
    if not pending:
        return request
    waiting = TurnRequest.model_validate(pending)
    return request.model_copy(update={
        "intent": "suggest_recipes", "meal_type": request.meal_type or waiting.meal_type,
        "cuisine": request.cuisine or waiting.cuisine, "styles": request.styles or waiting.styles,
        "max_minutes": request.max_minutes or waiting.max_minutes,
        "exclude_ingredients": request.exclude_ingredients or waiting.exclude_ingredients,
    })


async def ingredient_validator(state: AgentState) -> Update:
    """Apply additions, removals and confirmation, and decide which ingredients may be used."""
    request = TurnRequest.model_validate(state["request"])
    came_from_photo = state.get("current_step") == "image_analyzer"
    awaiting = bool(state.get("awaiting_confirmation"))
    detected = state.get("detected_ingredients") or []
    uncertain = state.get("uncertain_ingredients") or []
    confirmed = state.get("confirmed_ingredients") or []
    pending = state.get("pending_request")

    removed = {normalise(name) for name in request.remove_ingredients}
    detected, uncertain, confirmed = (
        [item for item in items if normalise(item["name"]) not in removed] for items in (detected, uncertain, confirmed)
    )
    confirmed = _merge(confirmed, [user_ingredient(name) for name in request.add_ingredients])

    if came_from_photo:
        # Detections are never used for recipes until the user has checked them.
        if request.intent == "suggest_recipes" or request.meal_type:
            pending = {**_with_pending(request, pending).model_dump(), "intent": "suggest_recipes", "add_ingredients": [], "remove_ingredients": []}
    elif awaiting and (request.intent == "confirm_inventory" or request.add_ingredients or request.remove_ingredients):
        # A correction accepts the rest of the list. Uncertain items count only when named.
        already_typed = [Ingredient(**item) for item in confirmed]
        confirmed = _merge(_merge([], [Ingredient(**item) for item in detected]), already_typed)
        uncertain, awaiting = [], False
        request = TurnRequest.model_validate(pending or {"intent": "suggest_recipes"})
        pending = None
    elif awaiting and request.intent == "suggest_recipes":
        pending = request.model_dump()
    elif not awaiting and pending and request.add_ingredients:
        request, pending = _with_pending(request, pending), None

    update: Update = {
        "current_step": "ingredient_validator", "request": request.model_dump(), "pending_request": pending,
        "detected_ingredients": detected, "uncertain_ingredients": uncertain,
        "confirmed_ingredients": confirmed, "available_ingredients": [item["name"] for item in confirmed],
        "awaiting_confirmation": awaiting,
    }
    if not awaiting and not confirmed and request.intent != "substitution":
        if request.intent == "suggest_recipes":
            update["pending_request"] = request.model_dump()
        update |= _failure(AgentError(
            "empty_inventory",
            "I don't have any ingredients to work with yet. Upload a photo of your fridge or tell me what you have.",
        ), "ingredient_validator")
    return update


def _describe(items: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- {item['name']} ({item['category']}, about {item['confidence']:.0%} sure)" for item in items
    )


async def ingredient_confirmation(state: AgentState) -> Update:
    """Ask the user to check the detected list.

    The turn ends here. The question is remembered through `awaiting_confirmation`, and the next
    message on the same thread is read as the answer.
    """
    parts = []
    if state.get("detected_ingredients"):
        parts.append("Here's what I can see in your photo:\n" + _describe(state["detected_ingredients"]))
    if state.get("uncertain_ingredients"):
        parts.append("I'm not sure about these, so I'll leave them out unless you tell me you have them:\n"
                     + _describe(state["uncertain_ingredients"]))
    if state.get("confirmed_ingredients"):
        parts.append("You've already told me you have: " + ", ".join(state["available_ingredients"]) + ".")
    parts.append("Is that right? Reply \"yes\", or tell me what to add or remove. "
                 "The percentages are the model's estimates, and I can't judge freshness from a photo.")
    text = "\n\n".join(parts)
    # `part` lets the web page show this as a card instead of text.
    get_stream_writer()({"type": "token", "text": text, "part": "ingredients"})
    return {"current_step": "ingredient_confirmation", "messages": [AIMessage(text)]}


# --- recipe_planner / tools (the ReAct loop) ------------------------------------------------------


def _search_arguments(proposed: dict[str, Any], state: AgentState) -> dict[str, Any]:
    """Limit a proposed search to confirmed ingredients and add the user's constraints."""
    request = state["request"]
    excluded = request["exclude_ingredients"]
    blocked = forbidden_terms(state.get("dietary_preferences") or [], excluded)
    allowed = [name for name in state["available_ingredients"] if not conflicts([name], blocked)]
    wanted = proposed.get("ingredients") or []
    chosen = [name for name in allowed if any(normalise(name) == normalise(str(item)) for item in wanted)]
    if state.get("search_attempts", 0) > 0 and (not chosen or len(chosen) == len(allowed)):
        # Repeating the same search would return the same pages, so later attempts use fewer.
        chosen = allowed[: max(1, min(3, len(allowed) - 1))]
    return {
        "ingredients": chosen or allowed, "meal_type": request["meal_type"], "cuisine": request["cuisine"],
        "dietary": state.get("dietary_preferences") or [], "excluded": excluded,
        "styles": request["styles"],
    }


def _tool_request(name: str, arguments: dict[str, Any]) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": arguments, "id": f"call_{uuid4().hex[:12]}"}])


async def recipe_planner(state: AgentState) -> Update:
    """REASON: let the model choose the next tool, then check the choice before it runs."""
    settings = get_settings()
    request = state["request"]
    scratchpad = list(state.get("scratchpad") or [])
    rounds = state.get("tool_rounds", 0)
    is_substitution = request["intent"] == "substitution"
    stored = state.get("recipe_search_results") or []
    update: Update = {"current_step": "recipe_planner", "tool_rounds": rounds + 1}
    if rounds >= settings.max_tool_rounds or (is_substitution and scratchpad):
        return {**update, "scratchpad": [*scratchpad, AIMessage("DONE")]}

    if is_substitution:
        # Only one tool fits this goal, so there is nothing for the model to decide.
        return {**update, "scratchpad": [_tool_request(suggest_substitutions.name, {
            "ingredient": request["substitute_for"], "available_ingredients": state["available_ingredients"]})]}

    context = "\n".join([
        f"User request: {state['user_request'] or 'Suggest recipes'}",
        f"Available ingredients: {', '.join(state['available_ingredients']) or 'none'}",
        f"Meal: {request['meal_type'] or 'any'}. Avoid: {', '.join(request['exclude_ingredients']) or 'nothing'}. "
        f"Diet: {', '.join(state.get('dietary_preferences') or []) or 'none stated'}",
        "Recipes already found: " + ("; ".join(recipe["title"] for recipe in stored) or "none"),
    ])
    call: dict[str, Any] | None = None
    try:
        reply = await call_with_tools(
            [SystemMessage(PLANNER_PROMPT), HumanMessage(context), *scratchpad], PLANNER_TOOLS, run_name="plan_next_step"
        )
        if reply.tool_calls:
            call = dict(reply.tool_calls[0])
    except AgentError:
        # The rules below still choose a sensible tool when the model cannot.
        call = None

    if call and call["name"] == search_recipes.name:
        message = _tool_request(search_recipes.name, _search_arguments(call["args"], state))
    elif stored and not scratchpad and not state.get("search_attempts") and not request["meal_type"] and not request["styles"]:
        message = AIMessage("DONE")
    else:
        # Suggestions must come from a cited page, so a search is needed when none are stored.
        message = _tool_request(search_recipes.name, _search_arguments({}, state))
    return {**update, "scratchpad": [*scratchpad, message]}


def _tool_result(message: AIMessage, content: str) -> ToolMessage:
    return ToolMessage(content, tool_call_id=message.tool_calls[0]["id"], name=message.tool_calls[0]["name"])


async def tool_executor(state: AgentState) -> Update:
    """ACT for every tool except search, which has its own node."""
    message = state["scratchpad"][-1]
    call = message.tool_calls[0]
    available = {tool.name: tool for tool in PLANNER_TOOLS}
    try:
        observation = str(await available[call["name"]].ainvoke(call["args"]))
    except Exception as error:
        observation = f"The tool failed: {classify_error(error, call['name']).message}"
    return {
        "current_step": "tool_executor", "scratchpad": [*state["scratchpad"], _tool_result(message, observation)],
        "observations": [*(state.get("observations") or []), observation],
    }


async def tavily_recipe_search(state: AgentState) -> Update:
    """ACT: search the web for recipes."""
    message = state["scratchpad"][-1]
    arguments = message.tool_calls[0]["args"]
    _progress(f"Searching recipes with {', '.join(arguments['ingredients'][:6])}...")
    update: Update = {"search_attempts": state.get("search_attempts", 0) + 1}
    try:
        found = await search_recipes.ainvoke(arguments)
    except Exception as error:
        return {**update, **_failure(classify_error(error, "Live recipe search"), "tavily_recipe_search")}
    return {
        **update, "current_step": "tavily_recipe_search", "recipe_search_results": found,
        # Page text stays out of the planner's context: it is untrusted, and titles are enough.
        "scratchpad": [*state["scratchpad"], _tool_result(message, f"Found {len(found)} recipe pages.")],
    }


# --- recipe_evaluator -----------------------------------------------------------------------------


async def recipe_evaluator(state: AgentState) -> Update:
    """OBSERVE: filter by diet, match against the kitchen, then rank."""
    _progress("Comparing recipes with your ingredients...")
    settings = get_settings()
    request = state["request"]
    available = state["available_ingredients"]
    blocked = forbidden_terms(state.get("dietary_preferences") or [], request["exclude_ingredients"])
    seen = set(state.get("shown_recipe_urls") or [])
    limit = request["max_minutes"]
    ranked = []
    for recipe in state.get("recipe_search_results") or []:
        if request["wants_different"] and recipe["url"] in seen:
            continue
        # Without a readable list neither the match nor the user's diet can be checked.
        if not recipe["ingredients"] or conflicts([recipe["title"], *recipe["ingredients"]], blocked):
            continue
        match = await calculate_ingredient_match.ainvoke(
            {"recipe_ingredients": recipe["ingredients"], "available_ingredients": available})
        time = await calculate_recipe_time.ainvoke(
            {key: recipe[key] for key in ("prep_minutes", "cook_minutes", "total_minutes")})
        if match["coverage"] < MIN_COVERAGE or (limit and (time["total_minutes"] or 0) > limit):
            continue
        score = 0.5 * match["coverage"] + 0.4 * match["inventory_use"] + 0.1 * recipe["has_instructions"]
        if limit and time["total_minutes"] is None:
            # The page may still fit the limit, but recipes known to fit come first.
            score -= 0.5
        ranked.append((score, {**recipe, "match": match, "time": time}))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    chosen = [recipe for _, recipe in ranked[: settings.max_recommendations]]
    scratchpad = list(state.get("scratchpad") or [])
    if not chosen:
        scratchpad.append(HumanMessage("None of those recipes suit the ingredients and constraints. Search differently."))
    return {
        "current_step": "recipe_evaluator", "recommended_recipes": chosen, "scratchpad": scratchpad,
        "shown_recipe_urls": list(dict.fromkeys([*(state.get("shown_recipe_urls") or []), *(recipe["url"] for recipe in chosen)])),
        "selected_recipe": 0, "missing_ingredients": chosen[0]["match"]["missing"] if chosen else [],
    }


# --- error_handler --------------------------------------------------------------------------------


async def error_handler(state: AgentState) -> Update:
    """Retry an unreadable image result, or hand a clear explanation to the response step.

    Timeouts and rate limits were already retried around the call itself. Only a malformed answer is
    worth another pass through the image node.
    """
    retries = state.get("retry_count", 0)
    is_image_error = state.get("current_step") == "image_analyzer"
    if is_image_error and state.get("error_kind") == "malformed_response" and retries < get_settings().max_retries:
        _progress("That didn't work, trying the photo once more...")
        return {"retry_count": retries + 1, "error_kind": None, "error_message": None}
    message = state.get("error_message") or "Something went wrong."
    if is_image_error and state.get("error_kind") not in ("unclear_image", "no_food", "invalid_image"):
        message = f"I couldn't analyse the photo. {message} You can type your ingredients instead."
    await asyncio.to_thread(discard_upload, state.get("image_path"))
    return {"error_message": message, "image_path": None}


# --- response_generator ---------------------------------------------------------------------------


def _facts(recipe: dict[str, Any]) -> list[str]:
    facts = []
    for label, key in (("Prep", "prep_minutes"), ("Cook", "cook_minutes")):
        if recipe[key] is not None:
            facts.append(f"{label} {recipe[key]} min")
    if recipe["time"]["total_minutes"]:
        facts.append(f"Total {recipe['time']['total_minutes']} min")
    if not facts:
        facts.append("Time not stated")
    difficulty, is_estimate = difficulty_of(recipe)
    facts.append(f"Difficulty: {difficulty}" + (f" (my estimate from {len(recipe['ingredients'])} ingredients)" if is_estimate else ""))
    facts.append(f"Serves {recipe['servings']}" if recipe["servings"] else "Servings not stated")
    return facts


def _source(recipe: dict[str, Any]) -> str:
    return f"[{recipe['site']}]({recipe['url']})"


def _recipe_card(index: int, recipe: dict[str, Any]) -> str:
    match = recipe["match"]
    lines = [f"**{index}. {recipe['title']}**", f"- {' | '.join(_facts(recipe))}",
             f"- Uses: {', '.join(match['matched'])}",
             f"- You'd still need: {', '.join(match['missing']) or 'nothing else'}"]
    if match["pantry"]:
        lines.append(f"- Check you have: {', '.join(match['pantry'])}")
    lines.append(f"- Source: {_source(recipe)}")
    return "\n".join(lines)


def _remove_unknown_links(text: str, allowed_urls: set[str]) -> str:
    """Keep only links to pages the search returned.

    Markdown also makes links from addresses without a scheme, such as `[x](//site)`, so every link
    target is checked and not only text that looks like a web address.
    """

    def check(found: re.Match[str]) -> str:
        return found.group() if found.group().rstrip(".,") in allowed_urls else "[link removed]"

    def check_target(found: re.Match[str]) -> str:
        # The added space stops Markdown from reading the brackets as a link.
        return found.group() if found.group(1) in allowed_urls else "] (link removed"

    text = re.sub(r"<+(?=[a-z/!?])", "", text, flags=re.I)
    text = re.sub(r"!+(?=\[)", "", text)
    text = re.sub(r"\](?=:)", "] ", text)
    text = re.sub(r"\]\(([^\s)]*)", check_target, text)
    return re.sub(r"(?:[a-z][a-z0-9+.-]{0,20}://|www\.)[^\s)\]>]+", check, text, flags=re.I)


async def _whole_words(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """Hold text back until a word is complete, so that a web address is always checked whole."""
    buffer = ""
    async for chunk in chunks:
        buffer += chunk
        cut = max(buffer.rfind(" "), buffer.rfind("\n")) + 1
        if cut:
            yield buffer[:cut]
            buffer = buffer[cut:]
    if buffer:
        yield buffer


def _preference_note(state: AgentState) -> str:
    preferences = state.get("dietary_preferences") or []
    if not preferences:
        return ""
    return (f"\n\nI filtered these for: {', '.join(preferences)}. "
            "That check only covers listed ingredients, so please read labels if you have an allergy.")


def _plan_reply(state: AgentState) -> tuple[str, str | None, str]:
    """Return fixed text before, a prompt for the model (or `None`), and fixed text after.

    Facts such as ingredients, times and links are fixed text, so the model cannot misquote them.
    """
    request = state["request"]
    recipes = state.get("recommended_recipes") or []
    available = ", ".join(state.get("available_ingredients") or []) or "none recorded"
    intent = request["intent"]

    if state.get("error_kind"):
        message = state.get("error_message") or "Something went wrong."
        if state.get("current_step") != "tavily_recipe_search":
            return message, None, ""
        diet = ", ".join([*(state.get("dietary_preferences") or []), *[f"no {n}" for n in request["exclude_ingredients"]]])
        return (
            f"{message} I can't look up recipes right now, so these are general ideas without a source:\n\n",
            f"Suggest two simple {request['meal_type']} dishes for these ingredients: {available}. Requirements: {diet or 'none'}. "
            "One line each. Say what else each dish needs. Do not name a website or give times.",
            "\n\nAsk me again in a little while and I'll search for full recipes.",
        )
    if intent == "show_recipe" and recipes:
        number = request["recipe_number"]
        if not 1 <= number <= len(recipes):
            return f"I've suggested {len(recipes)} recipe(s) so far. Which one would you like?", None, ""
        recipe = recipes[number - 1]
        header = (f"**{recipe['title']}**\n{' | '.join(_facts(recipe))}\n\n**Ingredients you have:** {', '.join(recipe['match']['matched'])}\n"
                  f"**Still needed:** {', '.join(recipe['match']['missing']) or 'nothing else'}\n"
                  + (f"**Check you have:** {', '.join(recipe['match']['pantry'])}\n" if recipe["match"]["pantry"] else "") + "\n")
        footer = f"\n\nSource: {_source(recipe)} (check it for any detail missing here)"
        if not recipe["has_instructions"]:
            return header + "The search didn't return the cooking steps for this one, so please follow them on the source page.", None, footer
        return header, (
            f"Write the cooking steps for {recipe['title']} as a short numbered list. Use only this page. If it does not "
            f"contain the steps, say so. Stop after the last step, and do not say which ingredients the user has.\n<web_content>\n{recipe['content']}\n</web_content>"), footer
    if intent == "substitution":
        current = recipes[state["selected_recipe"] - 1] if state.get("selected_recipe") else None
        return "", (
            f"The user asked: {state['user_request']}\nIngredient to replace: {request['substitute_for']}\n"
            f"Known substitutes: {'; '.join(state.get('observations') or []) or 'none'}\n"
            f"Recipe being discussed: {current['title'] if current else '; '.join(r['title'] for r in recipes) or 'none'}\n"
            f"Available ingredients: {available}\n"
            "Answer the question directly, then say how to adapt the dish. If the substitute is not in the available "
            "ingredients, mention that they would need it. If no substitute is known, say this is general cooking knowledge."), ""
    if intent == "suggest_recipes":
        if not recipes:
            return ("I searched but didn't find a recipe that fits your ingredients and preferences well. "
                    "Could you tell me a few more ingredients you have, or relax one of the limits?"), None, ""
        best = recipes[0]
        return "", (
            f"The user asked: {state['user_request'] or 'What can I cook?'}\nAvailable ingredients: {available}\n"
            f"Best match: {best['title']}. It uses {', '.join(best['match']['matched'])}. It also needs "
            f"{', '.join(best['match']['missing']) or 'nothing else'}.\n"
            "In one or two sentences, say which recipe you would pick and why it suits these ingredients. "
            "A full list follows automatically, so do not list recipes or steps."), (
            f"{_preference_note(state)}\n\nWould you like the full steps for one of these, or a swap for something you're missing?")
    if intent in ("update_inventory", "confirm_inventory", "show_inventory"):
        if state.get("available_ingredients"):
            return f"Your ingredients: {available}.\n\nWould you like recipe ideas for these?", None, ""
        return "I don't have any confirmed ingredients yet. Upload a photo or tell me what you have.", None, ""
    known = "; ".join(
        f"{i}. {r['title']} ({', '.join(_facts(r))}; missing: {', '.join(r['match']['missing']) or 'nothing'})"
        for i, r in enumerate(recipes, 1))
    return "", (
        f"The user said: {state['user_request']}\nAvailable ingredients: {available}\n"
        f"Diet and allergies on record: {', '.join(state.get('dietary_preferences') or []) or 'none'}\nRecipes suggested so far: {known or 'none'}\n"
        "Reply helpfully. If no ingredients are recorded, invite them to upload a photo or list what they have."), ""


async def response_generator(state: AgentState) -> Update:
    """RESPOND: stream the answer and store it as one message."""
    _progress("Preparing your answer...")
    writer = get_stream_writer()
    before, prompt, after = _plan_reply(state)
    parts: list[str] = []
    allowed = {recipe["url"] for recipe in state.get("recommended_recipes") or []}

    def emit(text: str, part: str = "") -> None:
        text = _remove_unknown_links(text, allowed)
        if text:
            parts.append(text)
            writer({"type": "token", "text": text, **({"part": part} if part else {})})

    emit(before)
    if prompt:
        history = recent_history((state.get("messages") or [])[:-1])
        conversation = [SystemMessage(SYSTEM_PROMPT + "\n" + STYLE_RULES), *history, HumanMessage(prompt)]
        try:
            async for text in _whole_words(stream_text(conversation, run_name="write_reply")):
                emit(text, "steps" if state["request"]["intent"] == "show_recipe" else "")
        except AgentError as error:
            # The fixed facts are still useful when the wording around them could not be written.
            emit(f"{error.message} " + ("Here is what I found:" if after else "Please try again."))
    if state["request"]["intent"] == "suggest_recipes" and not state.get("error_kind") and state.get("recommended_recipes"):
        cards = "\n\n".join(_recipe_card(i, recipe) for i, recipe in enumerate(state["recommended_recipes"], 1))
        emit(f"\n\n{cards}", "recipes")
    emit(after)
    update: Update = {"current_step": "response_generator", "messages": [AIMessage("".join(parts).strip())]}
    if state["request"]["intent"] == "show_recipe" and not state.get("error_kind"):
        number = state["request"]["recipe_number"]
        recipes = state.get("recommended_recipes") or []
        if 1 <= number <= len(recipes):
            update |= {"selected_recipe": number, "missing_ingredients": recipes[number - 1]["match"]["missing"]}
    return update
