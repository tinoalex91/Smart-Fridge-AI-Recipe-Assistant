"""Graph assembly.

    START -> input_router -> image_analyzer -> ingredient_validator -> ingredient_confirmation -> END
                    |                                  |
                    |                          recipe_planner <-> tool_executor
                    |                                  |  ^
                    |                      tavily_recipe_search |
                    |                                  v        |
                    |                           recipe_evaluator (loops while results are poor)
                    v                                  v
                    +----------------------> response_generator -> END

`error_handler` is reachable from every step that can fail.
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent import edges, nodes
from agent.state import AgentInput, AgentState
from config.settings import configure_tracing


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    builder = StateGraph(AgentState, input_schema=AgentInput)
    for node in (
        nodes.input_router, nodes.image_analyzer, nodes.ingredient_validator,
        nodes.ingredient_confirmation, nodes.recipe_planner, nodes.tool_executor,
        nodes.tavily_recipe_search, nodes.recipe_evaluator, nodes.response_generator,
        nodes.error_handler,
    ):
        builder.add_node(node.__name__, node)

    # The possible targets of a conditional edge come from the routing function's return type, which
    # is also how LangGraph Studio draws them.
    builder.add_edge(START, "input_router")
    builder.add_conditional_edges("input_router", edges.route_input)
    builder.add_conditional_edges("image_analyzer", edges.route_image)
    builder.add_conditional_edges("ingredient_validator", edges.route_validation)
    builder.add_conditional_edges("recipe_planner", edges.route_planner)
    builder.add_conditional_edges("tavily_recipe_search", edges.route_search)
    builder.add_edge("tool_executor", "recipe_planner")
    builder.add_conditional_edges("recipe_evaluator", edges.route_evaluation)
    builder.add_conditional_edges("error_handler", edges.route_error)
    builder.add_edge("ingredient_confirmation", END)
    builder.add_edge("response_generator", END)
    return builder.compile(checkpointer=checkpointer, name="smart_fridge_agent")


configure_tracing()

# Loaded by LangGraph Studio through langgraph.json. The Studio server adds its own persistence, so
# this copy has no checkpointer; main.py builds one with `create_checkpointer()`.
graph = build_graph()
