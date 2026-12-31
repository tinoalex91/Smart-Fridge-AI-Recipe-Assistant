"""Ingredient names, categories and the photo-to-inventory pipeline."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from config.settings import get_settings
from models.vision_model import VisionResult, detect_ingredients
from services.errors import AgentError
from services.image_processor import prepare_image

# Single words separated by spaces, then multi-word names separated by "|".
CATEGORIES: dict[str, str] = {
    "Vegetable": (
        "tomato onion capsicum potato carrot cabbage cauliflower broccoli spinach lettuce cucumber "
        "garlic ginger mushroom pea corn eggplant okra zucchini celery radish beetroot pumpkin leek "
        "kale chilli|green chilli|green bean|spring onion|sweet potato"
    ),
    "Fruit": "apple banana orange lemon lime mango grape strawberry blueberry pineapple avocado pear peach watermelon papaya",
    "Dairy": "milk paneer cheese butter yogurt cream ghee|sour cream|cream cheese|cottage cheese",
    "Meat": "chicken beef pork lamb mutton bacon ham sausage turkey",
    "Seafood": "fish salmon tuna prawn shrimp crab",
    "Egg": "egg",
    "Protein": "tofu tempeh lentil chickpea bean",
    "Grain": "rice bread pasta noodle oat flour quinoa tortilla roti semolina|english muffin",
    "Sauce": "ketchup mayonnaise mustard|soy sauce|hot sauce|tomato sauce",
    "Spice": "turmeric cumin coriander cinnamon oregano basil pepper salt paprika mint|garam masala",
}
_CATEGORY_BY_NAME = {
    name: category
    for category, words in CATEGORIES.items()
    for group in [words.split("|")]
    for name in [*group[0].split(), *group[1:]]
}

# Different words for one ingredient. Every name is compared in its right-hand form.
ALIASES = {
    "bell pepper": "capsicum", "sweet pepper": "capsicum", "red pepper": "capsicum",
    "green pepper": "capsicum", "shimla mirch": "capsicum", "curd": "yogurt", "yoghurt": "yogurt",
    "dahi": "yogurt", "cilantro": "coriander", "aubergine": "eggplant", "brinjal": "eggplant",
    "courgette": "zucchini", "ladyfinger": "okra", "bhindi": "okra", "scallion": "spring onion",
    "green onion": "spring onion", "indian cottage cheese": "paneer", "chili": "chilli",
    "chile": "chilli", "chillies": "chilli", "chilies": "chilli", "garbanzo bean": "chickpea",
    "catsup": "ketchup", "mayo": "mayonnaise", "aloo": "potato", "palak": "spinach",
}

# Labels a model uses when it is guessing at a whole shelf. They do not identify an ingredient.
GENERIC_NAMES = {
    "food", "vegetable", "fruit", "meat", "dairy", "sauce", "condiment", "spice", "grain", "seafood",
    "beverage", "drink", "leftover", "container", "bottle", "jar", "ingredient", "item", "snack",
    "unknown", "other", "produce", "herb", "plastic container", "food container", "packaged food",
}

_IRREGULAR = {"tomatoes": "tomato", "potatoes": "potato", "mangoes": "mango", "leaves": "leaf",
              "loaves": "loaf", "radishes": "radish", "peaches": "peach", "hummus": "hummus",
              "asparagus": "asparagus", "couscous": "couscous", "molasses": "molasses"}


def _singular(word: str) -> str:
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    if word.endswith("ies") and len(word) > 4 and word not in ("cookies", "brownies"):
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]
    return word


def normalise(name: str) -> str:
    """Canonical lowercase singular form used for every comparison."""
    words = re.sub(r"[^\w\s&'-]", " ", name.lower()).split()
    text = " ".join(_singular(ALIASES.get(word, word)) for word in words)
    for alias, canonical in ALIASES.items():
        if " " in alias:
            text = re.sub(rf"\b{alias}\b", canonical, text)
    return text


def categorise(name: str) -> str:
    canonical = normalise(name)
    if canonical in _CATEGORY_BY_NAME:
        return _CATEGORY_BY_NAME[canonical]
    words = canonical.split()
    return _CATEGORY_BY_NAME.get(words[-1], "Other") if words else "Other"


class Ingredient(BaseModel):
    name: str
    category: str = "Other"
    # The model's own estimate, not a calibrated probability. `None` for typed ingredients.
    confidence: float | None = Field(None, ge=0, le=1)
    status: Literal["detected", "uncertain", "confirmed"] = "detected"


class Detection(BaseModel):
    ingredients: list[Ingredient] = Field(default_factory=list)
    uncertain_items: list[Ingredient] = Field(default_factory=list)
    additional_observations: list[str] = Field(default_factory=list)


def user_ingredient(name: str) -> Ingredient:
    label = " ".join(name.split()).strip(" .,").capitalize()
    return Ingredient(name=label, category=categorise(name), status="confirmed")


def clean_detections(result: VisionResult) -> Detection:
    """Drop generic or malformed names, merge duplicates and split by confidence."""
    threshold = get_settings().confidence_threshold
    detection = Detection(additional_observations=[text[:200] for text in result.additional_observations])
    best: dict[str, Ingredient] = {}
    for item in result.ingredients:
        key = normalise(item.name)
        # Text printed inside a photo can end up in a name, so only short plain names are kept.
        if not key or key in GENERIC_NAMES or not re.fullmatch(r"[\w\s&'()/-]{2,40}", item.name):
            continue
        known = categorise(item.name)
        ingredient = Ingredient(
            name=item.name.strip().capitalize(),
            category=known if known != "Other" else item.category.strip().title()[:20] or "Other",
            confidence=round(item.confidence, 2),
            status="detected" if item.confidence >= threshold else "uncertain",
        )
        previous = best.get(key)
        if previous is None or (previous.confidence or 0) < item.confidence:
            best[key] = ingredient
    for ingredient in best.values():
        target = detection.ingredients if ingredient.status == "detected" else detection.uncertain_items
        target.append(ingredient)
    return detection


async def analyse_photo(path: str) -> Detection:
    """Run the full pipeline. Raises an [`AgentError`] rather than returning guesses."""
    image = prepare_image(path)
    unclear = AgentError(
        "unclear_image",
        "I can't make out the ingredients in that photo. Could you upload a clearer, well-lit one, "
        "or type the ingredients you have?",
    )
    if image.is_unusable:
        raise unclear
    result = await detect_ingredients(image)
    if not result.shows_food:
        raise AgentError(
            "no_food", "I don't see any food in that photo. Could you upload one of your fridge or type your ingredients?"
        )
    detection = clean_detections(result)
    if result.image_quality == "unclear" or not (detection.ingredients or detection.uncertain_items):
        raise unclear
    return detection
