"""Tavily recipe search and extraction of recipe facts from the returned page text.

Facts are parsed from the page rather than generated. A field that the page does not state stays
empty, and the agent tells the user that it was not available.
"""

from __future__ import annotations

import re
from urllib.parse import quote, unquote, urlsplit

from pydantic import BaseModel, Field
from tavily import AsyncTavilyClient

from config.settings import get_settings
from services.errors import AgentError, with_retries
from services.ingredient_extractor import normalise

RELIABLE_SITES = [
    "indianhealthyrecipes.com", "vegrecipesofindia.com", "hebbarskitchen.com", "allrecipes.com",
    "bbcgoodfood.com", "seriouseats.com", "simplyrecipes.com", "budgetbytes.com", "food.com",
    "cookieandkate.com", "loveandlemons.com", "tarladalal.com", "archanaskitchen.com",
]
EXCLUDED_SITES = [
    "youtube.com", "pinterest.com", "facebook.com", "instagram.com", "tiktok.com", "reddit.com",
    "quora.com", "amazon.com", "scribd.com",
]
MAX_CONTENT = 7000
# Page text is cut to this size before any pattern runs on it.
MAX_RAW = 60_000

_UNITS = (
    r"cups?|tbsp?s?|tablespoons?|tsps?|teaspoons?|grams?|gms?|pcs|g|kg|ml|l|litres?|liters?|oz|ounces?|lbs?|pounds?|"
    r"cloves?|pinch(?:es)?|inch(?:es)?|pieces?|slices?|cans?|tins?|bunch|sprigs?|handful|small|medium|large|heaped"
)
_PREPARATION = (
    r"\b(?:finely|roughly|thinly|freshly|coarsely|lightly|chopped|sliced|diced|minced|grated|crushed|cubed|crumbled|"
    r"peeled|beaten|cooked|boiled|melted|softened|ground|fresh|optional|divided|as needed|as required|to taste|about|approximately|total|cut into.*)\b"
)
_STOP = re.compile(
    r"^(?:instructions?|directions?|method|steps?|preparation|notes?|nutrition|equipment|how to|tips|"
    r"video|step.by.step|procedure|substitut|faq|variations|recipe card)", re.I
)
_DURATION = r"((?:\d{1,4}\s{0,3}(?:hours?|hrs?|minutes?|mins?|h|m)\b[\s,]{0,5}(?:and\s{1,3})?){1,4})"


class Recipe(BaseModel):
    title: str
    url: str
    site: str
    ingredients: list[str] = Field(default_factory=list)
    prep_minutes: int | None = None
    cook_minutes: int | None = None
    total_minutes: int | None = None
    servings: str | None = None
    difficulty: str | None = None
    calories: int | None = None
    image: str | None = None
    has_instructions: bool = False
    content: str = ""


def _plain_lines(markdown: str) -> list[str]:
    text = re.sub(r"!\[[^\[\]\n]{0,300}\]\([^()\s]{0,1000}\)", "", markdown)
    text = re.sub(r"\[([^\[\]\n]{0,300})\]\([^()\n]{0,1000}\)", r"\1", text)
    text = re.sub(r"[*_`]{2,}|\\", "", text)
    # Collapsing spaces keeps the later patterns from rescanning long runs of them.
    return [" ".join(line.split()) for line in text.splitlines() if line.strip()]


def _safe_label(text: str, limit: int) -> str:
    """Text without links or markup. Titles and ingredients come from websites and are shown beside links."""
    # Markup goes first, so that removing it cannot join the parts of a hidden address.
    text = re.sub(r"[\[\]<>*_`#|{}\\~^$@=\x00-\x1f]", " ", text)
    text = re.sub(r"(?:[a-z][a-z0-9+.-]{0,20}://|www\.)\S*", " ", text, flags=re.I).replace("://", " ")
    return " ".join(text.split())[:limit].strip()


def _ingredient_name(line: str) -> str:
    """`- 200 grams paneer, cubed (soft)` becomes `paneer`."""
    text = re.sub(r"\([^)]*\)?", " ", line)
    text = re.sub(r"[▢☐•`*\[\]]", " ", text)
    text = re.split(r"[,:;]| – | - | or ", text)[0]
    text = re.sub(r"[\d¼½¾⅓⅔⅛⅜/⁄.–~-]+", " ", text)
    text = re.sub(rf"\b(?:{_UNITS})\b\.?", " ", text, flags=re.I)
    text = re.sub(_PREPARATION, " ", text, flags=re.I)
    return re.sub(r"^(?:of|a|an|the|to)\s+", "", " ".join(text.split()), flags=re.I).strip(" .")


def _ingredient_sections(lines: list[str]) -> list[list[str]]:
    """Ingredient lists that are known to be complete.

    Tavily cuts long pages, sometimes in the middle of the list. A short list would make a recipe
    look like a perfect match and could hide an allergen, so a list counts only when the page
    continues with another section after it.
    """
    sections = []
    for index, line in enumerate(lines):
        heading = line.strip("#*: ").lower()
        if len(heading) > 60 or not re.search(r"\bingredients(?: list| needed| required)?$|^ingredients\b", heading):
            continue
        following: list[str] = []
        is_complete = False
        for candidate in lines[index + 1 : index + 60]:
            bare = candidate.strip("#*: ")
            if _STOP.match(bare) or re.search(r"\bingredients$", bare, re.I):
                is_complete = True
                break
            following.append(candidate)
        if not is_complete:
            continue
        bullets = [item[1:].strip() for item in following if re.match(r"[-*+•▢]\s*", item)]
        quantities = [item for item in following if re.match(r"[\d¼½¾⅓⅔⅛]", item) and len(item) < 120]
        # Lists for several parts of a dish contain sub-headings such as "#### Marinade".
        chosen = bullets if len(bullets) >= 3 else quantities
        sections.append([item for item in chosen if not item.startswith("#")])
    return [section for section in sections if len(section) >= 3]


def _minutes(text: str) -> int:
    # Recipe cards repeat units ("10 minutes mins"), so each number is read with its first unit.
    total = 0
    for amount, unit in re.findall(r"(\d+)\s*(h|m)", text.lower()):
        total += int(amount) * (60 if unit == "h" else 1)
    return total


def _find_time(text: str, label: str) -> int | None:
    found = re.search(rf"{label}\s{{0,3}}(?:time)?[\s:|*\-–]{{0,20}}{_DURATION}", text, re.I)
    minutes = _minutes(found.group(1)) if found else 0
    return minutes if 0 < minutes <= 24 * 60 else None


def _find_image(raw: str, title: str) -> str | None:
    """The first photo whose description shares a word with the title, which skips logos and adverts."""
    words = {word for word in normalise(title).split() if len(word) > 3 and word not in ("recipe", "easy", "with")}
    for alt, url in re.findall(r"!\[([^\[\]\n]{3,300})\]\((https://[^()\s]{5,500})\)", raw):
        is_photo = re.search(r"\.(?:jpe?g|png|webp)(?:$|\?)", url, re.I)
        # Preparation photos show bowls or pans rather than the dish.
        is_other = re.search(r"logo|ingredient|method|step|process", f"{alt} {url}", re.I)
        if is_photo and not is_other and words & set(normalise(alt).split()):
            return url
    return None


def is_collection(title: str) -> bool:
    """Whether a page lists many recipes ("25 Paneer Recipes") rather than describing one."""
    return bool(
        re.search(r"\b\d{1,3}\+?\s+(?:\w+[\s-]+){0,6}(?:recipes|ideas|dishes|meals|ways)\b", title, re.I)
        or re.search(r"\brecipes\b(?!.*\brecipe\b)", re.split(r"\s[-|–•]\s", title)[0], re.I)
    )


def _recipe_title(title: str, url: str, lines: list[str]) -> str:
    """The dish name. Search sometimes returns the page address as its title, so the heading and address are tried next."""
    heading = next((line[2:] for line in lines if line.startswith("# ")), "")
    address = re.sub(r"[-_]+", " ", unquote(urlsplit(url).path).rstrip("/").rsplit("/", 1)[-1]).capitalize()
    for candidate in (title, heading, address):
        if name := _safe_label(re.split(r"\s[|–•]\s|\s-\s", candidate[:300])[0], 120):
            return name
    return "Untitled recipe"


def parse_recipe(title: str, url: str, raw: str) -> Recipe:
    lines = _plain_lines(raw[:MAX_RAW])
    title = _recipe_title(title, url, lines)
    text = "\n".join(lines)
    ingredients: list[str] = []
    sections = _ingredient_sections(lines)
    if sections:
        # Food blogs introduce ingredients in prose before the recipe card; the card has quantities.
        best = max(sections, key=lambda items: sum(bool(re.match(r"[\d¼½¾⅓⅔⅛]", i)) for i in items))
        names = [_safe_label(_ingredient_name(item[:300]), 60) for item in best]
        unique = {normalise(name): name for name in names if 2 <= len(name) <= 45}
        ingredients = list(unique.values())[:30]
    servings = re.search(r"\b(?:servings?|serves|yields?)[\s:|*]{0,20}(\d{1,2})\b", text, re.I)
    difficulty = re.search(r"\b(?:difficulty|skill level)[\s:|*]{0,20}(easy|medium|moderate|hard|beginner)\b", text, re.I)
    calories = re.search(r"\bcalories[\s:|*]{0,20}(\d{2,4})\s{0,3}(?:k?cal)?\b", text, re.I)
    method = re.search(r"^#*\s*\**(?:instructions?|directions?|method|preparation|how to (?:make|cook)|step)\b", text, re.I | re.M)
    # The content keeps the ingredient list and method; the start of a blog page is navigation.
    anchor = re.search(r"^#*\s*\**ingredients\b", text, re.I | re.M)
    start = anchor.start() if anchor else method.start() if method else 0
    return Recipe(
        title=title,
        url=url,
        site=urlsplit(url).netloc.removeprefix("www."),
        ingredients=ingredients,
        prep_minutes=_find_time(text, r"prep(?:aration)?"),
        cook_minutes=_find_time(text, r"cook(?:ing)?"),
        total_minutes=_find_time(text, r"total"),
        servings=servings.group(1) if servings else None,
        difficulty=difficulty.group(1).lower() if difficulty else None,
        calories=int(calories.group(1)) if calories else None,
        image=_find_image(raw[:MAX_RAW], title),
        has_instructions=method is not None and method.start() >= start,
        # Without angle brackets the page cannot close the tag that marks it as untrusted.
        content=re.sub(r"[<>]", " ", text[start : start + MAX_CONTENT]),
    )


def build_query(ingredients: list[str], *, meal_type: str = "", cuisine: str = "", dietary: list[str] | None = None, excluded: list[str] | None = None, styles: list[str] | None = None) -> str:
    parts = ["Easy", *(styles or [])[:3], *(dietary or [])[:2], cuisine, meal_type, "recipe using", ", ".join(ingredients[:6])]
    if excluded:
        parts.append("without " + ", ".join(excluded[:3]))
    return " ".join(part for part in parts if part)[:380]


async def search_recipe_pages(query: str) -> list[Recipe]:
    """Search Tavily and return unique single-recipe pages. Raises an [`AgentError`] on failure."""
    settings = get_settings()
    if settings.tavily_api_key is None:
        raise AgentError("auth", "Live recipe search is not configured (TAVILY_API_KEY is missing).")
    client = AsyncTavilyClient(api_key=settings.tavily_api_key.get_secret_value())
    response = await with_retries(
        lambda: client.search(
            query,
            max_results=settings.tavily_max_results,
            include_raw_content="markdown",
            include_domains=RELIABLE_SITES,
            include_domains_mode="prefer",
            exclude_domains=EXCLUDED_SITES,
            timeout=settings.tavily_timeout,
        ),
        service="Live recipe search",
        timeout=settings.tavily_timeout + 2,
        retries=settings.max_retries,
        delay=settings.retry_delay,
    )
    recipes: dict[str, Recipe] = {}
    titles: set[str] = set()
    for item in response.get("results", []):
        # Brackets and spaces would end a Markdown link early.
        url, title = quote(str(item.get("url", "")), safe=":/?#@!$&*+,;=%~'"), str(item.get("title", ""))[:300]
        parts = urlsplit(url)
        key = parts.netloc.removeprefix("www.") + parts.path.rstrip("/")
        if parts.scheme not in ("http", "https") or key in recipes or is_collection(title):
            continue
        recipe = parse_recipe(title, url, item.get("raw_content") or item.get("content") or "")
        if is_collection(recipe.title) or normalise(recipe.title) in titles:
            continue
        titles.add(normalise(recipe.title))
        recipes[key] = recipe
    return list(recipes.values())
