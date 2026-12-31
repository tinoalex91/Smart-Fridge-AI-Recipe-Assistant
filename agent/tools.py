"""Tools with structured schemas. Each has one job and returns JSON-compatible data."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from services.ingredient_extractor import analyse_photo
from services.recipe_matcher import match_ingredients
from services.recipe_search import build_query, search_recipe_pages
from services.substitutions import find_substitutions


class ImageArgs(BaseModel):
    image_path: str = Field(description="Local path of the uploaded photo")


class SearchArgs(BaseModel):
    ingredients: list[str] = Field(description="Main ingredients to cook with, from the available list")
    meal_type: Literal["", "breakfast", "lunch", "dinner", "snack"] = Field("", description="Meal, if requested")
    cuisine: str = Field("", description="Cuisine, if requested")
    dietary: list[str] = Field(default_factory=list, description="Diets to respect, such as vegetarian")
    excluded: list[str] = Field(default_factory=list, description="Ingredients the recipe must not use")
    styles: list[str] = Field(default_factory=list, description="Wishes such as healthy or under 20 minutes")


class MatchArgs(BaseModel):
    recipe_ingredients: list[str] = Field(description="Ingredients the recipe needs")
    available_ingredients: list[str] = Field(description="Ingredients the user has confirmed")


class SubstitutionArgs(BaseModel):
    ingredient: str = Field(description="The ingredient to replace")
    available_ingredients: list[str] = Field(default_factory=list, description="Ingredients the user has")


class TimeArgs(BaseModel):
    prep_minutes: int | None = Field(None, ge=0)
    cook_minutes: int | None = Field(None, ge=0)
    total_minutes: int | None = Field(None, ge=0, description="Total stated by the recipe, if any")


@tool(args_schema=ImageArgs)
async def analyse_fridge_image(image_path: str) -> dict[str, Any]:
    """Identify the food ingredients visible in an uploaded photo, with confidence estimates."""
    return (await analyse_photo(image_path)).model_dump()


@tool(args_schema=SearchArgs)
async def search_recipes(
    ingredients: list[str], meal_type: str = "", cuisine: str = "",
    dietary: list[str] | None = None, excluded: list[str] | None = None, styles: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Search cooking websites for recipes that use the given ingredients."""
    query = build_query(ingredients, meal_type=meal_type, cuisine=cuisine, dietary=dietary, excluded=excluded, styles=styles)
    return [recipe.model_dump() for recipe in await search_recipe_pages(query)]


@tool(args_schema=MatchArgs)
def calculate_ingredient_match(recipe_ingredients: list[str], available_ingredients: list[str]) -> dict[str, Any]:
    """Compare a recipe's ingredients with the kitchen: what is matched, missing or a basic to check."""
    return match_ingredients(recipe_ingredients, available_ingredients).model_dump()


@tool(args_schema=SubstitutionArgs)
def suggest_substitutions(ingredient: str, available_ingredients: list[str] | None = None) -> list[dict[str, Any]]:
    """Find replacements for an ingredient, listing any the user already has first."""
    return find_substitutions(ingredient, available_ingredients or [])


@tool(args_schema=TimeArgs)
def calculate_recipe_time(
    prep_minutes: int | None = None, cook_minutes: int | None = None, total_minutes: int | None = None
) -> dict[str, Any]:
    """Work out a recipe's total time from the times its page states."""
    parts = [value for value in (prep_minutes, cook_minutes) if value is not None]
    # A stated total can include resting time that prep and cook times leave out.
    total = max(total_minutes or 0, sum(parts)) or None
    return {"total_minutes": total, "is_complete": total_minutes is not None or len(parts) == 2}


# `analyse_fridge_image` is left out: the image node calls it with the uploaded path. A model that
# could choose the path would be able to open other files on this machine.
PLANNER_TOOLS = [search_recipes, calculate_ingredient_match, suggest_substitutions, calculate_recipe_time]
