"""Router node — DAG dependency resolver and step dispatcher.

The Router inspects the execution plan and completed steps to determine
which step should execute next. It handles:
- Dependency resolution (a step runs only when all its depends_on are complete)
- Agent dispatching (sets current_step_id and routes to the right agent node)
- Iteration control (prevents infinite loops)
- Completion detection (all steps done → route to narrator)
"""

from __future__ import annotations

import logging
from typing import Any

from ..state import BIState, StreamEvent

logger = logging.getLogger(__name__)

# Maximum iterations to prevent infinite loops
MAX_ITERATIONS = 10


async def router_node(state: BIState) -> dict:
    """Resolve next step in the DAG and route to appropriate agent.

    This node is called repeatedly. Each invocation:
    1. Checks which steps are completed
    2. Finds the next eligible step (all dependencies satisfied)
    3. Sets current_step_id for the next agent to pick up
    4. Returns routing information used by conditional edges
    """
    session_id = state.get("session_id", "unknown")
    execution_plan = state.get("execution_plan")
    completed_steps = state.get("completed_steps", [])
    iteration_count = state.get("iteration_count", 0)

    logger.info(
        f"[{session_id}] Router: iteration={iteration_count}, "
        f"completed={len(completed_steps)}"
    )

    events: list[StreamEvent] = []

    # Guard against infinite loops
    if iteration_count >= MAX_ITERATIONS:
        logger.warning(f"[{session_id}] Router hit max iterations ({MAX_ITERATIONS})")
        events.append(
            {"node": "router", "status": "complete",
             "message": "Max iterations reached — finalizing",
             "data": {"reason": "max_iterations"}}
        )
        return {
            "current_step_id": "__done__",
            "iteration_count": iteration_count + 1,
            "stream_events": events,
        }

    # If no plan, route to narrator with whatever we have
    if not execution_plan or not execution_plan.get("steps"):
        return {
            "current_step_id": "__done__",
            "iteration_count": iteration_count + 1,
            "stream_events": events,
        }

    all_steps = execution_plan["steps"]

    # Update completed_steps from step_results
    step_results = state.get("step_results", [])
    completed_ids = set(completed_steps)
    for sr in step_results:
        if sr.get("status") in ("success", "error", "partial"):
            completed_ids.add(sr["step_id"])

    # Find next eligible step
    next_step = _find_next_step(all_steps, completed_ids)

    if next_step is None:
        # All steps complete — proceed to narrator
        logger.info(f"[{session_id}] All plan steps complete ({len(completed_ids)} steps)")
        events.append(
            {"node": "router", "status": "complete",
             "message": f"All {len(completed_ids)} steps complete — synthesizing narrative",
             "data": {"completed_steps": list(completed_ids)}}
        )
        return {
            "current_step_id": "__done__",
            "completed_steps": list(completed_ids),
            "iteration_count": iteration_count + 1,
            "stream_events": events,
        }

    # Set the next step for execution
    logger.info(
        f"[{session_id}] Router dispatching: step={next_step['step_id']}, "
        f"agent={next_step['agent']}, tool={next_step['tool']}"
    )

    events.append(
        {"node": "router", "status": "progress",
         "message": f"Dispatching: {next_step['description'][:60]}",
         "data": {"step_id": next_step["step_id"], "agent": next_step["agent"],
                  "tool": next_step["tool"]}}
    )

    return {
        "current_step_id": next_step["step_id"],
        "completed_steps": list(completed_ids),
        "iteration_count": iteration_count + 1,
        "stream_events": events,
    }


def get_next_agent(state: BIState) -> str:
    """Determine which agent node to route to based on current_step_id.

    Used as the routing function for conditional edges after the router node.
    """
    current_step_id = state.get("current_step_id", "")

    # Terminal conditions
    if current_step_id == "__done__":
        return "narrator"

    if state.get("errors"):
        return "error_terminal"

    # Look up the step in the plan
    execution_plan = state.get("execution_plan")
    if not execution_plan or not execution_plan.get("steps"):
        return "narrator"

    for step in execution_plan["steps"]:
        if step["step_id"] == current_step_id:
            agent = step["agent"]
            tool = step.get("tool", "")

            # Route web_intel/news tools to deep_research agent regardless of declared agent
            if tool in ("web_search", "deep_research", "news_fetch", "trends_fetch") or agent == "deep_research":
                return "deep_research"

            # Map agent names to node names
            agent_node_map = {
                "data_engineer": "data_engineer",
                "data_scientist": "data_scientist",
                "product_analyst": "product_analyst",
                "strategy_consultant": "strategy_consultant",
                "deep_research": "deep_research",
            }
            return agent_node_map.get(agent, "data_engineer")

    # Fallback
    return "narrator"


def _find_next_step(steps: list[dict], completed_ids: set[str]) -> dict | None:
    """Find the next step whose dependencies are all satisfied.

    Prioritizes by:
    1. All depends_on must be in completed_ids
    2. Not already completed
    3. Lower priority number first (1 = highest priority)
    """
    eligible = []

    for step in steps:
        step_id = step["step_id"]

        # Skip already completed steps
        if step_id in completed_ids:
            continue

        # Check all dependencies are satisfied
        depends_on = step.get("depends_on", [])
        if all(dep in completed_ids for dep in depends_on):
            eligible.append(step)

    if not eligible:
        return None

    # Sort by priority (lower = higher priority)
    eligible.sort(key=lambda s: s.get("priority", 5))

    return eligible[0]
