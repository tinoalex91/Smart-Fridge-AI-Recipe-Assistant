"""Deterministic comparison of recipes with the kitchen inventory. No model is involved."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from services.ingredient_extractor import normalise

# Reported as "check you have", never assumed to be available.
PANTRY_BASICS = ("salt", "oil", "black pepper", "sugar", "water")

# An ingredient word inside one of these phrases is a different ingredient.
COMPOUNDS = {
    "milk": ("coconut milk", "condensed milk", "almond milk", "soy milk", "milk powder"),
    "butter": ("peanut butter", "almond butter", "butter chicken"),
    "cream": ("ice cream", "cream cheese", "cream of tartar", "coconut cream"),
    "cheese": ("cream cheese", "cottage cheese"),
    "tomato": ("tomato ketchup", "tomato sauce", "tomato paste", "tomato puree"),
    "onion": ("onion powder", "spring onion"),
    "garlic": ("garlic powder",),
    "ginger": ("ginger powder",),
    "corn": ("corn flour", "corn starch", "cornflour"),
    "rice": ("rice flour", "rice vinegar"),
    "potato": ("sweet potato", "potato starch"),
    "pepper": ("black pepper", "white pepper"),
    "coriander": ("coriander powder", "coriander seed"),
    "egg": ("egg noodle",),
    "chicken": ("chicken stock", "chicken broth"),
    "fish": ("fish sauce",),
}

_MEAT = ("chicken", "beef", "pork", "lamb", "mutton", "bacon", "ham", "turkey", "sausage", "fish",
         "salmon", "tuna", "prawn", "shrimp", "crab", "anchovy", "gelatin", "keema", "meat")
_DAIRY = ("milk", "paneer", "cheese", "butter", "ghee", "yogurt", "cream", "buttermilk",
          "mozzarella", "parmesan", "cheddar", "feta", "ricotta", "halloumi", "khoya", "whey")
_GLUTEN = ("wheat", "flour", "bread", "pasta", "noodle", "semolina", "maida", "barley", "roti", "tortilla")
_NUTS = ("nut", "almond", "cashew", "walnut", "peanut", "pistachio", "hazelnut", "pecan")
DIET_RULES: dict[str, tuple[str, ...]] = {
    "vegetarian": _MEAT, "vegan": (*_MEAT, *_DAIRY, "egg", "honey", "mayonnaise"), "eggless": ("egg",),
    "dairy": _DAIRY, "lactose": _DAIRY, "gluten": _GLUTEN, "nut": _NUTS, "peanut": ("peanut",),
    "egg": ("egg", "mayonnaise"), "shellfish": ("prawn", "shrimp", "crab", "lobster"), "seafood": ("fish", "salmon", "tuna", "prawn", "shrimp", "crab"),
    "fish": ("fish", "salmon", "tuna", "anchovy"), "soy": ("soy", "tofu"), "pork": ("pork", "bacon", "ham"), "beef": ("beef",),
}


class MatchResult(BaseModel):
    # Names from the user's inventory, so replies use the user's own words.
    matched: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    pantry: list[str] = Field(default_factory=list)
    coverage: float = 0.0
    inventory_use: float = 0.0


def mentions(line: str, ingredient: str) -> bool:
    """Whether a recipe line calls for `ingredient`, ignoring compounds such as coconut milk."""
    text, name = normalise(line), normalise(ingredient)
    if not name:
        return False
    for compound in COMPOUNDS.get(name, ()):
        text = text.replace(compound, " ")
    return re.search(rf"\b{re.escape(name)}\b", text) is not None


def difficulty_of(recipe: dict[str, Any]) -> tuple[str, bool]:
    """The page's difficulty, or an estimate from the ingredient count, and whether it is an estimate."""
    if recipe["difficulty"]:
        return recipe["difficulty"], False
    return ("easy" if len(recipe["ingredients"]) <= 10 else "medium"), True


def match_ingredients(recipe_ingredients: list[str], available: list[str]) -> MatchResult:
    result = MatchResult()
    matched_lines = 0
    for line in recipe_ingredients:
        owned = [name for name in available if mentions(line, name)]
        if owned:
            matched_lines += 1
            result.matched += [name for name in owned if name not in result.matched]
        elif any(re.search(rf"\b{basic}\b", normalise(line)) for basic in PANTRY_BASICS):
            result.pantry.append(line)
        else:
            result.missing.append(line)
    needed = matched_lines + len(result.missing)
    result.coverage = round(matched_lines / needed, 2) if needed else 0.0
    result.inventory_use = round(len(result.matched) / len(available), 2) if available else 0.0
    return result


def forbidden_terms(preferences: list[str], excluded: list[str]) -> list[str]:
    """Ingredient words ruled out by diets, allergies and one-off exclusions."""
    terms = [normalise(name) for name in excluded]
    for preference in preferences:
        text = normalise(preference)
        if "non-vegetarian" in text or "non vegetarian" in text:
            continue
        text = text.replace("-free", " free")
        rules = [words for key, words in DIET_RULES.items() if re.search(rf"\b{key}\b", text)]
        for words in rules:
            terms.extend(words)
        found = re.search(r"(?:allergic to|allergy to|no|without|avoid|dislike)\s+(.+)", text)
        if found and not rules:
            terms.append(found.group(1))
        elif text.endswith(" allergy") and not rules:
            terms.append(text.removesuffix(" allergy"))
    return list(dict.fromkeys(term for term in terms if term))


# Names that contain a restricted word but not the restricted food.
_FREE_OF = {
    "milk": ("coconut milk", "almond milk", "soy milk", "oat milk", "rice milk"),
    "butter": ("peanut butter", "almond butter", "cocoa butter"),
    "cream": ("coconut cream", "cream of tartar"),
    "flour": ("rice flour", "corn flour", "gram flour", "chickpea flour", "almond flour"),
    "noodle": ("rice noodle",),
    "egg": ("egg free",),
}


def conflicts(texts: list[str], terms: list[str]) -> list[str]:
    """Ruled-out terms found in `texts`.

    This is stricter than `mentions`: cream cheese is not cream when matching a recipe, but it still
    matters to someone who avoids dairy.
    """
    found = []
    for term in terms:
        for text in map(normalise, texts):
            for safe in _FREE_OF.get(term, ()):
                text = text.replace(safe, " ")
            if re.search(rf"\b{re.escape(term)}\b", text):
                found.append(term)
                break
    return found
