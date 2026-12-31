"""Conditional edges. Each function only reads the state and names the next node."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage

from agent.state import AgentState
from agent.tools import search_recipes
from config.settings import get_settings


def route_input(state: AgentState) -> Literal["image_analyzer", "ingredient_validator", "response_generator", "error_handler"]:
    if state.get("error_kind"):
        return "error_handler"
    if state.get("image_path"):
        return "image_analyzer"
    if state["request"]["intent"] in ("show_recipe", "general", "show_inventory"):
        return "response_generator"
    return "ingredient_validator"


def route_image(state: AgentState) -> Literal["ingredient_validator", "error_handler"]:
    return "error_handler" if state.get("error_kind") else "ingredient_validator"


def route_validation(state: AgentState) -> Literal["ingredient_confirmation", "recipe_planner", "response_generator", "error_handler"]:
    if state.get("error_kind"):
        return "error_handler"
    if state.get("awaiting_confirmation"):
        return "ingredient_confirmation"
    if state["request"]["intent"] in ("suggest_recipes", "substitution"):
        return "recipe_planner"
    return "response_generator"


def route_planner(state: AgentState) -> Literal["tavily_recipe_search", "tool_executor", "recipe_evaluator", "response_generator", "error_handler"]:
    """The ACT step: follow the model's tool call, or finish when it made none."""
    if state.get("error_kind"):
        return "error_handler"
    last = state["scratchpad"][-1] if state.get("scratchpad") else None
    if isinstance(last, AIMessage) and last.tool_calls:
        is_search = last.tool_calls[0]["name"] == search_recipes.name
        return "tavily_recipe_search" if is_search else "tool_executor"
    # No tool was needed: recipes found earlier are ranked again for the new request.
    return "recipe_evaluator" if state["request"]["intent"] == "suggest_recipes" else "response_generator"


def route_search(state: AgentState) -> Literal["recipe_evaluator", "error_handler"]:
    return "error_handler" if state.get("error_kind") else "recipe_evaluator"


def route_evaluation(state: AgentState) -> Literal["recipe_planner", "response_generator"]:
    """Search again while nothing suitable was found, up to the configured limits."""
    settings = get_settings()
    can_retry = (
        state.get("search_attempts", 0) < settings.max_search_attempts
        and state.get("tool_rounds", 0) < settings.max_tool_rounds
    )
    return "recipe_planner" if not state.get("recommended_recipes") and can_retry else "response_generator"


def route_error(state: AgentState) -> Literal["image_analyzer", "response_generator"]:
    """`error_handler` clears `error_kind` only when the image step should run again."""
    return "response_generator" if state.get("error_kind") else "image_analyzer"
