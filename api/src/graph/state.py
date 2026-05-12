"""Agent graph state definition — supports DAG-based multi-agent execution."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


# ─── Execution Plan Types ───────────────────────────────────────────────────────

class PlanStep(TypedDict):
    """A single step in the orchestrator's execution DAG."""
    step_id: str  # Unique identifier for this step
    agent: str  # Target agent: "data_engineer", "data_scientist", "product_analyst", "strategy_consultant"
    tool: str  # Specific tool/capability to use (e.g., "cube_query", "web_scrape", "time_series")
    description: str  # Human-readable description of what this step does
    depends_on: list[str]  # List of step_ids that must complete before this step
    inputs: dict[str, Any]  # Parameters/context for this step
    priority: int  # Execution priority (lower = higher priority, for tie-breaking)


class ExecutionPlan(TypedDict):
    """The orchestrator's full execution plan (a DAG of PlanSteps)."""
    intent: str  # Primary intent classification
    sub_intents: list[str]  # Secondary intents (multi-domain queries)
    steps: list[PlanStep]
    reasoning: str  # Why this plan was chosen
    complexity: str  # "simple" | "moderate" | "complex"
    estimated_agents: list[str]  # Which agents will be involved


# ─── Metric & Data Spec Types ───────────────────────────────────────────────────

class MetricSpec(TypedDict):
    """Specification of what data to fetch from Cube."""
    cube: str
    measures: list[str]
    dimensions: list[str]
    filters: dict[str, Any]
    time_dimension: str | None


class DataRequest(TypedDict):
    """A request from one agent to another for additional data."""
    requesting_agent: str
    target_agent: str
    description: str
    parameters: dict[str, Any]


# ─── Step Result Types ───────────────────────────────────────────────────────────

class StepResult(TypedDict):
    """Result of a single executed step in the DAG."""
    step_id: str
    agent: str
    status: str  # "success" | "error" | "partial"
    artifact_ids: list[str]  # References to shared context artifacts
    summary: str  # Brief textual summary of what was produced
    confidence: float  # 0.0 - 1.0
    metadata: dict[str, Any]  # Additional context (row counts, model params, etc.)


# ─── Analysis & Narrative Types ──────────────────────────────────────────────────

class AnalysisResult(TypedDict):
    """Output from the data scientist node."""
    analysis_type: str
    results: list[dict[str, Any]]
    confidence: float
    model_used: str
    parameters: dict[str, Any]
    explanation: str


class InsightCard(TypedDict):
    """A single insight card rendered in the UI."""
    card_type: str  # "market_basket" | "huff_gravity" | "predictive" | "pricing" | "nlp" | "strategy" | "error"
    title: str
    summary: str
    data: dict[str, Any]
    xai: dict[str, Any]  # model, confidence, provenance
    actions: list[dict[str, str]]


class NarrativeOut(TypedDict):
    """Output from the narrator node."""
    summary: str
    insight_cards: list[InsightCard]
    provenance: dict[str, Any]


# ─── Event Types ─────────────────────────────────────────────────────────────────

class StreamEvent(TypedDict):
    """An event emitted for SSE streaming."""
    node: str
    status: str  # "start" | "complete" | "error" | "progress"
    message: str
    data: dict[str, Any] | None


class ErrorEvent(TypedDict):
    """A structured error event."""
    node: str
    error_type: str
    message: str
    recoverable: bool


# ─── Main State ──────────────────────────────────────────────────────────────────

class BIState(TypedDict):
    """Main state object passed through the LangGraph agent graph.

    Design principles:
    - Large data is stored in SharedContext artifacts, only IDs passed here
    - errors and stream_events use append-only reducers (operator.add)
    - step_results accumulates outputs from each completed DAG step
    - The router node inspects execution_plan + step_results to determine next steps
    """
    # ── Input ──
    user_query: str
    session_id: str

    # ── Orchestrator Output ──
    execution_plan: ExecutionPlan | None
    intent: str  # Primary intent (backward compat)
    metric_spec: MetricSpec | None  # For simple Cube-only queries

    # ── DAG Execution State ──
    current_step_id: str  # Which step is currently being executed
    completed_steps: list[str]  # Step IDs that have completed
    step_results: Annotated[list[StepResult], operator.add]  # Results from all completed steps
    pending_data_requests: list[DataRequest]  # Cross-agent data requests (feedback loops)

    # ── Shared Context Reference ──
    artifact_summary: dict[str, Any]  # Compact summary from SharedContext.get_summary()

    # ── Legacy Fields (backward compat for existing tools) ──
    raw_data: dict[str, Any] | None
    analysis: AnalysisResult | None

    # ── Final Output ──
    narrative: NarrativeOut | None

    # ── Observability ──
    errors: Annotated[list[ErrorEvent], operator.add]
    confidence: float  # Rolling minimum across all nodes
    stream_events: Annotated[list[StreamEvent], operator.add]
    iteration_count: int  # Guard against infinite loops (max 3 iterations)
