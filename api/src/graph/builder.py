"""LangGraph graph builder — DAG-based multi-agent execution with dynamic routing.

Architecture:
    orchestrator → router → [agent] → router → [agent] → ... → narrator
                      ↑_________________________↓

The router node acts as a dispatcher, inspecting the execution plan DAG and
routing to the appropriate agent node based on dependency resolution.
After each agent completes, control returns to the router for the next step.
"""

from __future__ import annotations

import logging
from pathlib import Path

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from .state import BIState
from .nodes import (
    orchestrator_node,
    data_engineer_node,
    data_scientist_node,
    narrator_node,
    error_terminal_node,
)
from .nodes.product_analyst import product_analyst_node
from .nodes.strategy_consultant import strategy_consultant_node
from .nodes.deep_research import deep_research_node
from .nodes.bottom_line import bottom_line_node
from .nodes.router import router_node, get_next_agent
from ..settings import settings

logger = logging.getLogger(__name__)


def _route_after_orchestrator(state: BIState) -> str:
    """Route from orchestrator — go to router if plan exists, error if not."""
    if state.get("errors"):
        return "error_terminal"

    # Conversational responses have narrative set directly — skip to end
    if state.get("narrative"):
        return "bottom_line"

    execution_plan = state.get("execution_plan")
    if not execution_plan or not execution_plan.get("steps"):
        # No valid plan — check if we have a legacy intent
        intent = state.get("intent", "unknown")
        if intent in ("market_basket", "huff_gravity"):
            return "router"
        return "error_terminal"

    return "router"


def _route_after_router(state: BIState) -> str:
    """Route from router to the appropriate agent node."""
    if state.get("errors"):
        return "error_terminal"

    return get_next_agent(state)


def _route_after_agent(state: BIState) -> str:
    """Route from any agent back to router (or to error_terminal on failure)."""
    if state.get("errors"):
        # Check if the error is recoverable
        errors = state.get("errors", [])
        if errors and errors[-1].get("recoverable"):
            # Recoverable error — continue with remaining steps
            return "router"
        return "error_terminal"

    # Success — go back to router for next step
    return "router"


def build_graph(checkpointer=None) -> StateGraph:
    """Build and compile the LangGraph agent graph.

    Graph topology:
        orchestrator → [conditional] → router
        router → [conditional] → data_engineer | data_scientist | product_analyst | strategy_consultant | narrator | error_terminal
        data_engineer → router (loop back)
        data_scientist → router (loop back)
        product_analyst → router (loop back)
        strategy_consultant → router (loop back)
        narrator → END
        error_terminal → END

    Args:
        checkpointer: Optional checkpointer for state persistence.

    Returns:
        Compiled StateGraph ready for invocation.
    """
    workflow = StateGraph(BIState)

    # ── Add all nodes ──
    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("router", router_node)
    workflow.add_node("data_engineer", data_engineer_node)
    workflow.add_node("data_scientist", data_scientist_node)
    workflow.add_node("product_analyst", product_analyst_node)
    workflow.add_node("strategy_consultant", strategy_consultant_node)
    workflow.add_node("deep_research", deep_research_node)
    workflow.add_node("narrator", narrator_node)
    workflow.add_node("bottom_line", bottom_line_node)
    workflow.add_node("error_terminal", error_terminal_node)

    # ── Set entry point ──
    workflow.set_entry_point("orchestrator")

    # ── Orchestrator → Router or Error or Direct Response ──
    workflow.add_conditional_edges(
        "orchestrator",
        _route_after_orchestrator,
        {
            "router": "router",
            "bottom_line": "bottom_line",
            "error_terminal": "error_terminal",
        },
    )

    # ── Router → Agent dispatch ──
    workflow.add_conditional_edges(
        "router",
        _route_after_router,
        {
            "data_engineer": "data_engineer",
            "data_scientist": "data_scientist",
            "product_analyst": "product_analyst",
            "strategy_consultant": "strategy_consultant",
            "deep_research": "deep_research",
            "narrator": "narrator",
            "error_terminal": "error_terminal",
        },
    )

    # ── Agent nodes → back to Router ──
    workflow.add_conditional_edges(
        "data_engineer",
        _route_after_agent,
        {
            "router": "router",
            "error_terminal": "error_terminal",
        },
    )

    workflow.add_conditional_edges(
        "data_scientist",
        _route_after_agent,
        {
            "router": "router",
            "error_terminal": "error_terminal",
        },
    )

    workflow.add_conditional_edges(
        "product_analyst",
        _route_after_agent,
        {
            "router": "router",
            "error_terminal": "error_terminal",
        },
    )

    workflow.add_conditional_edges(
        "strategy_consultant",
        _route_after_agent,
        {
            "router": "router",
            "error_terminal": "error_terminal",
        },
    )

    workflow.add_conditional_edges(
        "deep_research",
        _route_after_agent,
        {
            "router": "router",
            "error_terminal": "error_terminal",
        },
    )

    # ── Terminal edges ──
    # Narrator flows to Bottom Line for executive synthesis
    workflow.add_edge("narrator", "bottom_line")
    workflow.add_edge("bottom_line", END)
    workflow.add_edge("error_terminal", END)

    # ── Setup checkpointer ──
    if checkpointer is None:
        checkpointer = MemorySaver()

    graph = workflow.compile(checkpointer=checkpointer)
    logger.info("Agent graph compiled (DAG-based routing with 6 agent nodes)")
    return graph
