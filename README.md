# Smart Fridge & AI Recipe Assistant

Take a photo of your fridge and find out what you can cook. This AI agent identifies the ingredients,
lets you correct the list, then searches cooking websites for recipes that use what you already have.

It runs on your own computer with a free, open-weight vision model. No OpenAI key is needed.

## What it does

- **Reads photos** (JPG, PNG, WEBP) of a fridge or counter, or takes a typed list of ingredients.
- **Checks with you first.** Detected items are not used until you confirm them, and unsure items are listed separately.
- **Finds real recipes** on the web, with a link to every source.
- **Shows what you have and what is missing** for each recipe, with times and servings when the page states them.
- **Remembers the conversation**, so "give me the second recipe" and "what about breakfast?" work.
- **Suggests swaps**, such as tofu for paneer, and gives cooking steps when you ask.
- **Filters by diet and allergy**, such as vegetarian or a nut allergy.
- **Follows requests** such as "a healthy dinner", "in 20 minutes" or "another recipe".
- **Keeps recipes you save**, plus a history of suggestions, in your browser.
- **Says when it cannot help**, for example when a photo is too blurry or search is down.

## See it in action

**1. Open the page and upload a photo**

<img src="docs/images/1-upload.png" alt="Start page with a sidebar, three feature cards, suggested questions and a message box with a photo button" width="640">

**2. Check what it found.** In a packed fridge like this it finds many items but not all, and
lists the ones it is less sure about separately.

<img src="docs/images/2-detected.png" alt="The uploaded fridge photo followed by a card of detected ingredients with confidence estimates and categories" width="640">

**3. Correct the list and get recipes.** Here **Edit ingredients** was used to remove butter and add
paneer, tomato and onion.
Each card can be opened for details, saved, or swapped for another suggestion.

<img src="docs/images/3-recipes.png" alt="A recipe card with a photo, ingredients you have, ingredients still needed, a source link and save button" width="640">

Fridge photo: "Inside of double sided refrigerator" by Candeadly, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
resized ([source](https://commons.wikimedia.org/wiki/File:Inside_of_double_sided_refrigerator.jpg)).

## How the agent works

1. **Read the message.** The agent works out whether you sent a photo, ingredients or a question.
2. **Look at the photo.** The vision model lists the foods it can see and how sure it is of each.
3. **Check with you.** You confirm or correct the list before it is used.
4. **Decide and search.** The agent chooses a tool, usually a web search with your ingredients.
5. **Compare.** Each recipe is checked against your ingredients, diet and allergies. If nothing fits, it searches once more.
6. **Answer.** You get the best matches with what you have, what is missing and the source.

[Technical details](#technical-details) has the full routing.

## What it is built with

| Technology | Used for |
| --- | --- |
| [LangGraph](https://langchain-ai.github.io/langgraph/) | The agent's steps, decisions, loops and conversation memory |
| [LangChain](https://python.langchain.com/) | Connecting to the models and defining the tools |
| [Qwen3-VL 4B](https://ollama.com/library/qwen3-vl) | Open-weight model that reads the photos and writes the replies |
| [Ollama](https://ollama.com) | Runs that model locally, free |
| [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers) | Optional hosted models (paid) |
| [Tavily](https://tavily.com) | Searching the web for recipes |
| [LangSmith](https://smith.langchain.com) | Tracing each step for debugging |
| [Pydantic](https://docs.pydantic.dev) | Checking settings, tool inputs and model output |
| [Pillow](https://pillow.readthedocs.io) | Checking and resizing photos |
| [Starlette](https://www.starlette.io) and Uvicorn | The local web page |
| pytest | Automated tests |

The agent has five tools: `analyse_fridge_image`, `search_recipes`, `calculate_ingredient_match`,
`suggest_substitutions` and `calculate_recipe_time`.

## Install

You need Python 3.11+ (3.12 is tested), [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
cd smart_fridge_agent
uv venv --python 3.12
uv pip install -r requirements.txt
ollama pull qwen3-vl:4b-instruct     # about 3 GB; reads images and calls tools
cp -n .env.example .env              # then add your keys; -n keeps an existing .env
.venv/bin/python main.py doctor      # checks keys, models and image support
```

## Run

```bash
.venv/bin/python web.py
```

Open http://localhost:8765 in your browser. The page is only reachable from this computer. Keep Ollama
running while you use it.

To use the terminal instead:

```bash
.venv/bin/python main.py                                        # chat
.venv/bin/python main.py ask "Paneer, onion, tomato, capsicum"  # one message
.venv/bin/python main.py ask --image evaluation/images/counter.jpg
```

In the chat, `/image "path/to/photo.jpg" What can I cook?` sends a photo, `/inventory` prints the
structured inventory, and `/new` starts a new conversation.

### LangGraph Studio

```bash
.venv/bin/langgraph dev
```

This starts a local API on port 2024 and opens Studio in your browser. You may need to sign in to
LangSmith. Choose `smart_fridge_agent`, then type ingredients or attach an image to a message.
`langgraph.json` points to `graph` in `agent/graph.py`.

## Configuration

Everything is set in `.env`; `.env.example` lists every common option and `config/settings.py` the rest.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TAVILY_API_KEY` | none | Recipe search |
| `LANGCHAIN_API_KEY`, `LANGCHAIN_TRACING_V2`, `LANGCHAIN_PROJECT` | project `smart-fridge-recipe-agent` | LangSmith. The `LANGSMITH_*` names also work |
| `MODEL_PROVIDER` | `ollama` | `ollama` or `huggingface` |
| `MODEL_NAME`, `VISION_MODEL_NAME` | chosen per provider | Text and vision models |
| `TEMPERATURE` / `EXTRACTION_TEMPERATURE` | 0.5 / 0.1 | Replies / ingredient extraction, routing and tool choice |
| `MAX_OUTPUT_TOKENS` / `EXTRACTION_MAX_OUTPUT_TOKENS` | 900 / 1200 | Output limits for the same two uses |
| `REQUEST_TIMEOUT` / `TAVILY_TIMEOUT` | 120 s / 25 s | Separate limits for models and search |
| `MAX_RETRIES`, `RETRY_DELAY` | 2, 1 s | Extra attempts, with the delay doubling each time |
| `STREAMING_ENABLED` | true | Send replies as they are written |
| `CONFIDENCE_THRESHOLD` | 0.8 | Items below this are shown as uncertain |

**Hosted Hugging Face models.** Set `MODEL_PROVIDER=huggingface` and `HF_TOKEN`. The default is
`google/gemma-4-31B-it` (Apache 2.0, accepts images, served by several providers). As of December 2026,
[Hugging Face's pricing page](https://huggingface.co/docs/inference-providers/pricing) gives free
accounts no included credits, so you must buy credits or have PRO. `main.py doctor` checks which
providers serve the chosen model.

## Technical details

```mermaid
flowchart TD
    START --> input_router
    input_router -->|photo| image_analyzer
    input_router -->|ingredients or request| ingredient_validator
    input_router -->|follow-up| response_generator
    image_analyzer --> ingredient_validator
    ingredient_validator -->|unchecked detections| ingredient_confirmation --> END
    ingredient_validator --> recipe_planner
    recipe_planner -->|search_recipes| tavily_recipe_search --> recipe_evaluator
    recipe_planner -->|other tools| tool_executor --> recipe_planner
    recipe_planner -->|earlier recipes still fit| recipe_evaluator
    recipe_planner -->|swap ready| response_generator
    recipe_evaluator -->|nothing suitable, attempts left| recipe_planner
    recipe_evaluator --> response_generator --> END
    image_analyzer & tavily_recipe_search & ingredient_validator -.->|failure| error_handler
    error_handler -.->|unreadable answer: retry| image_analyzer
    error_handler -.-> response_generator
```

| Node | What it does |
| --- | --- |
| `input_router` | Resets per-turn fields, reads the message into a typed request, accepts a new photo |
| `image_analyzer` | Calls `analyse_fridge_image`: validate, resize, detect, clean |
| `ingredient_validator` | Applies additions, removals and confirmation; sets the usable ingredients |
| `ingredient_confirmation` | Shows what was detected and ends the turn with a question |
| `recipe_planner` | REASON: the model picks the next tool; code checks the choice |
| `tavily_recipe_search` | ACT: searches the web |
| `tool_executor` | ACT: runs the other tools. Added to the nodes in the specification to complete the loop |
| `recipe_evaluator` | OBSERVE: filters by diet, compares with your ingredients, ranks |
| `response_generator` | Streams the reply |
| `error_handler` | Retries an unreadable image answer, otherwise prepares a clear explanation |

**Facts come from code, wording from the model.** Ingredients, times and links are parsed from the
pages Tavily returns and inserted as fixed text. The model writes the short introduction, cooking
steps, substitution advice and general answers. Any web address it writes that was not in the search
results is removed.

**Untrusted content.** Page text is passed as marked reference data to a call that has no tools. The
model can only search for ingredients you confirmed, and it cannot choose which image file is opened. Through
the API only attached photos are accepted, not file paths.

**Memory.** Each conversation has a `thread_id`. LangGraph's `InMemorySaver` stores its state after
every step, so a new message continues from the saved inventory, preferences and recipes. This is held
in memory only: **everything is forgotten when the application stops.** For lasting memory, pass a
database checkpointer to `build_graph()`.

**Retries.** Timeouts, rate limits, connection failures and server errors are retried with exponential
backoff. Rejected keys, missing credits and invalid requests are not. An unreadable image answer is
retried through the graph, and recipe search is attempted at most twice per message.

## Project layout

| Path | Contents |
| --- | --- |
| `agent/` | Graph, state, nodes, routing and tools |
| `models/` | Text and vision model calls |
| `services/` | Image checks, ingredient cleaning, recipe search, matching and substitutions |
| `prompts/`, `memory/`, `config/` | Prompts, conversation memory and settings |
| `web.py` | Local web server |
| `web/` | The page: `styles.css`, and one file per part of the screen in `js/components/` |
| `main.py` | Terminal chat and setup checks |
| `tests/`, `evaluation/` | Offline tests and live scenarios |

## Tests

```bash
.venv/bin/python -m pytest                                # offline, about 2 seconds
.venv/bin/python -m evaluation.evaluation                 # seven live scenarios, about 3 minutes
.venv/bin/python -m evaluation.evaluation --only typed    # one conversation
```

## Limitations

- **Crowded photos.** The 4B local model was accurate on clear photos of loose produce. In a packed
  fridge it finds many items but also guesses at closed containers, sometimes with high confidence.
  Check the list before you confirm it. Confidence values are the model's own estimates.
- **Allergies.** Recipes are filtered by ingredient words. That cannot cover every product or trace
  ingredients, so read labels.
- **Cut-off pages.** Tavily shortens long pages. Recipes with an incomplete ingredient list are skipped,
  and cooking steps may lack details, so the source is always linked.
- **Speed.** On an M1 with 16 GB, a typed list takes about 7 seconds, full steps about 30 and a photo
  15 to 50.
- **Privacy.** With tracing on, messages and photos are sent to LangSmith. Set
  `LANGCHAIN_TRACING_V2=false` to stop this. Ingredients are sent to Tavily to search. Photos attached
  in Studio or the web page are saved in a private temporary folder and deleted once analysed. Saved
  recipes and history stay in your browser. Recipe photos load directly from the recipe websites.
- Hosted Hugging Face generation has not been tested, because it needs a funded token.

## Next steps

A database checkpointer, fetching full recipe pages when Tavily cuts them, and
a labelled photo set to measure detection accuracy.
