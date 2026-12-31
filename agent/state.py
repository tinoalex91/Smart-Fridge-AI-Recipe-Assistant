"""Typed graph state.

Values are plain dicts and lists so that any checkpointer can serialise them. Fields without a
reducer are overwritten by a node's return value; `messages` uses `add_messages`, which appends.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

Intent = Literal[
    "suggest_recipes", "show_recipe", "substitution", "update_inventory",
    "confirm_inventory", "show_inventory", "general",
]


class MessageReading(BaseModel):
    """What the model reads from the current message."""

    intent: Intent = "general"
    add_ingredients: list[str] = Field(default_factory=list, max_length=30)
    remove_ingredients: list[str] = Field(default_factory=list, max_length=30)
    exclude_ingredients: list[str] = Field(default_factory=list, max_length=10)
    dietary_preferences: list[str] = Field(default_factory=list, max_length=8)
    meal_type: Literal["", "breakfast", "lunch", "dinner", "snack"] = ""
    cuisine: str = ""
    recipe_number: int = 0
    substitute_for: str = ""


class TurnRequest(MessageReading):
    """The full request. These extra fields are found by rule, so the model is not asked for them."""

    styles: list[str] = Field(default_factory=list)
    max_minutes: int = 0
    wants_different: bool = False


class AgentInput(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    image_path: str | None


class AgentState(AgentInput, total=False):
    conversation_id: str

    # Kept for the whole conversation
    detected_ingredients: list[dict[str, Any]]
    uncertain_ingredients: list[dict[str, Any]]
    confirmed_ingredients: list[dict[str, Any]]
    available_ingredients: list[str]
    dietary_preferences: list[str]
    recipe_search_results: list[dict[str, Any]]
    recommended_recipes: list[dict[str, Any]]
    selected_recipe: int
    shown_recipe_urls: list[str]
    missing_ingredients: list[str]
    awaiting_confirmation: bool
    # A recipe request that has to wait until ingredients are given or confirmed.
    pending_request: dict[str, Any] | None

    # Reset by `input_router` at the start of every turn
    user_request: str
    request: dict[str, Any]
    current_step: str
    # Tool calls and results of this turn. Kept apart from `messages` so that the conversation
    # history holds only what the user and the assistant said.
    scratchpad: list[AnyMessage]
    tool_rounds: int
    search_attempts: int
    retry_count: int
    observations: list[str]
    error_kind: str | None
    error_message: str | None
    error_retryable: bool
