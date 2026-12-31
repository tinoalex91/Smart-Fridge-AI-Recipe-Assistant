"""A small curated substitution table, so that suggestions do not depend on model recall."""

from __future__ import annotations

from services.ingredient_extractor import normalise

SUBSTITUTIONS: dict[str, list[tuple[str, str]]] = {
    "paneer": [
        ("Firm tofu", "same amount; press it for 15 minutes and add a little extra salt or lemon"),
        ("Halloumi", "same amount; reduce the salt in the dish"),
    ],
    "tofu": [("Paneer", "same amount; contains dairy"), ("Chickpeas", "same weight, cooked")],
    "cream": [("Yogurt", "same amount; stir in off the heat so it does not split"), ("Coconut milk", "same amount; adds coconut flavour")],
    "yogurt": [("Sour cream", "same amount"), ("Milk with lemon juice", "1 cup milk to 1 tbsp lemon; thinner")],
    "butter": [("Oil", "about three quarters of the amount"), ("Ghee", "same amount")],
    "ghee": [("Butter", "same amount"), ("Oil", "same amount; milder flavour")],
    "milk": [("Unsweetened soy or oat milk", "same amount")],
    "egg": [("Ground flaxseed and water", "1 tbsp flax to 3 tbsp water per egg, for baking only"), ("Crumbled tofu", "about 60 g per egg, for scrambles")],
    "onion": [("Shallots", "same amount"), ("Leek", "same amount; milder")],
    "garlic": [("Garlic powder", "1/8 tsp per clove")],
    "ginger": [("Ground ginger", "1/4 tsp per tbsp of fresh ginger")],
    "tomato": [("Tinned tomatoes", "same amount"), ("Tomato puree with water", "1 part puree to 1 part water")],
    "capsicum": [("Zucchini", "same amount; shorter cooking time"), ("Carrot", "same amount; slice thinly")],
    "rice": [("Quinoa", "same amount; check the packet for water"), ("Cauliflower rice", "same volume; cook for 5 minutes")],
    "coriander": [("Parsley", "same amount; milder"), ("Mint", "half the amount")],
    "lemon": [("Lime", "same amount"), ("Vinegar", "half the amount")],
    "chicken": [("Firm tofu", "same weight"), ("Chickpeas", "same weight, cooked")],
    "flour": [("Oat flour", "same weight; denser result")],
    "soy sauce": [("Tamari", "same amount; check the label if avoiding gluten")],
    "garam masala": [("Cumin with a pinch of cinnamon", "similar warmth, simpler flavour")],
}


def find_substitutions(ingredient: str, available: list[str]) -> list[dict[str, object]]:
    """Known substitutes, with those already in the kitchen first."""
    owned = [normalise(name) for name in available]
    options = [
        {"name": name, "how": how, "in_inventory": any(item in normalise(name) for item in owned if item)}
        for name, how in SUBSTITUTIONS.get(normalise(ingredient), [])
    ]
    return sorted(options, key=lambda option: not option["in_inventory"])
