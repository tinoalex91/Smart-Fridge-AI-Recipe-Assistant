from agent.state import TurnRequest
from tests.conftest import Chat, World

LIST = "Paneer, onion, tomato, capsicum."


async def test_second_recipe_is_recalled_without_searching_again(chat: Chat, world: World) -> None:
    suggested = (await chat.send(LIST))["recommended_recipes"]
    world.requests["Give me the second recipe."] = TurnRequest(intent="show_recipe", recipe_number=2)
    state = await chat.send("Give me the second recipe.")
    assert state["messages"][-1].text.startswith(f"**{suggested[1]['title']}**")
    assert suggested[1]["url"] in state["messages"][-1].text
    assert state["selected_recipe"] == 2 and len(world.queries) == 1


async def test_recipe_number_out_of_range_is_not_invented(chat: Chat, world: World) -> None:
    await chat.send(LIST)
    world.requests["Give me the fifth recipe"] = TurnRequest(intent="show_recipe", recipe_number=5)
    state = await chat.send("Give me the fifth recipe")
    assert "Which one" in state["messages"][-1].text


async def test_inventory_is_reused_for_a_new_constraint(chat: Chat, world: World) -> None:
    await chat.send(LIST)
    text = "Can I make something without rice?"
    world.requests[text] = TurnRequest(intent="suggest_recipes", exclude_ingredients=["rice"])
    state = await chat.send(text)
    assert state["available_ingredients"] == ["Paneer", "Onion", "Tomato", "Capsicum"]
    titles = [recipe["title"] for recipe in state["recommended_recipes"]]
    assert titles and "Vegetable Pulao" not in titles
    # The recipes already found still fit, so no new search is made.
    assert len(world.queries) == 1


async def test_substitution_uses_the_recipe_under_discussion(chat: Chat, world: World) -> None:
    await chat.send(LIST)
    world.requests["Give me the first recipe"] = TurnRequest(intent="show_recipe", recipe_number=1)
    await chat.send("Give me the first recipe")
    text = "Can I replace paneer with tofu?"
    world.requests[text] = TurnRequest(intent="substitution", add_ingredients=["tofu"], substitute_for="paneer")
    state = await chat.send(text)
    assert "Firm tofu" in world.prompts[-1] and "Paneer Bhurji Recipe" in world.prompts[-1]
    # Asking about tofu does not mean that the user has any.
    assert "Tofu" not in state["available_ingredients"]


async def test_added_and_removed_ingredients_are_remembered(chat: Chat, world: World) -> None:
    await chat.send(LIST)
    text = "I also have eggs but no onion"
    world.requests[text] = TurnRequest(intent="update_inventory", add_ingredients=["eggs"], remove_ingredients=["onion"])
    state = await chat.send(text)
    assert state["available_ingredients"] == ["Paneer", "Tomato", "Capsicum", "Eggs"]


async def test_threads_are_separate_and_memory_is_not_shared_between_runs(chat: Chat, world: World) -> None:
    await chat.send(LIST, thread="one")
    world.requests["What do I have?"] = TurnRequest(intent="show_inventory")
    assert "Paneer" in (await chat.send("What do I have?", thread="one"))["messages"][-1].text
    assert "don't have any confirmed" in (await chat.send("What do I have?", thread="two"))["messages"][-1].text
    assert "don't have any confirmed" in (await Chat().send("What do I have?", thread="one"))["messages"][-1].text
