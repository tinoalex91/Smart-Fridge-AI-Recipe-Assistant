"""Short-term memory.

A checkpointer saves the graph state after every step under a `thread_id`. Invoking the graph again
with the same id continues from that state, so each message only has to supply what is new.
`InMemorySaver` keeps everything in this process: it is lost when the application stops.
"""

from __future__ import annotations

from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

HISTORY_LIMIT = 8


def create_checkpointer() -> InMemorySaver:
    return InMemorySaver()


def new_thread_id() -> str:
    return uuid4().hex


def thread_config(thread_id: str) -> RunnableConfig:
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 40,
        "run_name": "smart_fridge_turn",
        "metadata": {"conversation_id": thread_id},
    }


def recent_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The latest messages, starting with a user message as some chat templates require."""
    recent = messages[-HISTORY_LIMIT:]
    while recent and not isinstance(recent[0], HumanMessage):
        recent = recent[1:]
    return recent
