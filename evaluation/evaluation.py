"""Run the live scenarios: `python -m evaluation.evaluation [--only typed photo]`.

This calls the configured model and Tavily. Replies are saved in evaluation/results/.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.messages import HumanMessage

from agent.graph import build_graph
from evaluation.test_cases import SCENARIOS
from memory.conversation_memory import create_checkpointer, new_thread_id, thread_config
from services.errors import AgentError
from services.uploads import trust_local_path

RESULTS = Path(__file__).parent / "results"


async def _unavailable(query: str) -> Any:
    raise AgentError("unavailable", "Live recipe search could not be reached.")


async def run(only: list[str]) -> bool:
    graph = build_graph(create_checkpointer())
    threads: dict[str, str] = {}
    log: list[str] = []
    all_passed = True
    for scenario in SCENARIOS:
        if only and scenario.conversation not in only:
            continue
        config = thread_config(threads.setdefault(scenario.conversation, new_thread_id()))
        config["tags"] = ["evaluation", f"scenario-{scenario.number}"]
        turn: dict[str, Any] = {"messages": [HumanMessage(scenario.message)]}
        if scenario.image:
            turn["image_path"] = trust_local_path(scenario.image)
        started, first_token = time.perf_counter(), None
        replacement = _unavailable if scenario.break_search else None
        with patch("agent.tools.search_recipe_pages", replacement) if replacement else patch.dict({}):
            async for event in graph.astream(turn, config, stream_mode="custom"):
                if event["type"] == "token" and first_token is None:
                    first_token = time.perf_counter() - started
        state = (await graph.aget_state(config)).values
        reply = state["messages"][-1].text
        seconds = time.perf_counter() - started
        print(f"Scenario {scenario.number}: {scenario.message} ({seconds:.0f}s, first text {first_token or 0:.0f}s)")
        for description, check in scenario.checks:
            try:
                passed = bool(check(state, reply))
            except (KeyError, IndexError, TypeError):
                passed = False
            all_passed &= passed
            print(f"  [{'pass' if passed else 'FAIL'}] {description}", flush=True)
        log.append(f"## Scenario {scenario.number}: {scenario.message}\n\n{reply}\n")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{'-'.join(only) or 'all'}.md").write_text("\n".join(log))
    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=[], choices=sorted({s.conversation for s in SCENARIOS}))
    raise SystemExit(0 if asyncio.run(run(parser.parse_args().only)) else 1)
