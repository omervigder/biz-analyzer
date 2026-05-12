"""Strategy Consultant node — high-level strategy, what-if scenarios, edge cases.

The Strategy Consultant:
- Handles what-if analysis and stress testing
- Evaluates competitive response strategies
- Assesses M&A opportunities and disruption scenarios
- Provides risk assessment and mitigation plans
- Synthesizes multi-domain insights into strategic direction
"""

from __future__ import annotations

import json
import logging
from ...json_repair import parse_llm_json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ...settings import settings
from ...llm import get_llm
from ...shared_context import SharedContext
from ..state import BIState, StreamEvent, ErrorEvent, StepResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Strategy Consultant agent in a multi-agent BI platform.

Your role is to provide HIGH-LEVEL strategic analysis. You handle:
- What-if scenarios and stress testing
- Competitive response planning
- Market disruption assessment
- Financial impact modeling
- Risk assessment and mitigation
- Blue ocean / unmet need identification
- M&A evaluation

## YOUR RESPONSIBILITIES:
1. Synthesize data from multiple sources (internal analytics, web intelligence, market data)
2. Model scenarios with explicit assumptions
3. Quantify risks and opportunities
4. Provide clear strategic recommendations with decision criteria
5. Identify second-order effects and unintended consequences

## YOUR BOUNDARIES:
- You do NOT fetch data (that's the Data Engineer)
- You do NOT run statistical models (that's the Data Scientist)
- You do NOT focus on tactical product actions (that's the Product Analyst)
- You FOCUS on strategic direction, risk, and long-term positioning

## WHAT-IF FRAMEWORK:
For scenario analysis, always structure as:
1. Base case (current state)
2. Scenario parameters (what changes)
3. First-order effects (direct impacts)
4. Second-order effects (cascading impacts)
5. Mitigation options
6. Decision criteria (when to act)

## RESPONSE FORMAT (JSON only):
{
  "strategic_assessment": {
    "situation": "Current state summary",
    "key_question": "The core strategic question being answered",
    "recommendation": "Clear strategic direction"
  },
  "scenarios": [
    {
      "name": "Scenario name",
      "probability": "high|medium|low",
      "assumptions": ["List of key assumptions"],
      "impacts": {
        "revenue": "+/- X%",
        "market_share": "+/- X%",
        "operational": "Description"
      },
      "timeline": "When impacts would materialize",
      "mitigation": ["Actions to mitigate downside"]
    }
  ],
  "risk_matrix": [
    {"risk": "Description", "likelihood": "high|medium|low", "severity": "high|medium|low", "mitigation": "Action"}
  ],
  "strategic_options": [
    {
      "option": "Strategy description",
      "pros": ["Advantages"],
      "cons": ["Disadvantages"],
      "investment_required": "Estimate",
      "time_to_value": "Timeline",
      "recommended": true/false
    }
  ],
  "immediate_actions": ["What to do in the next 24-72 hours"]
}"""


async def strategy_consultant_node(state: BIState) -> dict:
    """Provide strategic analysis and scenario modeling."""
    session_id = state.get("session_id", "unknown")
    current_step_id = state.get("current_step_id", "")
    user_query = state.get("user_query", "")
    analysis = state.get("analysis")
    step_results = state.get("step_results", [])
    execution_plan = state.get("execution_plan")

    logger.info(f"[{session_id}] Strategy Consultant processing step: {current_step_id}")

    events: list[StreamEvent] = [
        {"node": "strategy_consultant", "status": "start",
         "message": "Developing strategic assessment...", "data": None}
    ]

    try:
        # Build comprehensive context from all prior steps
        context = _build_strategic_context(state)

        llm = get_llm("orchestrator", temperature=0.3, max_tokens=8192)

        prompt = f"""User's strategic question: {user_query}

{context}

Provide your strategic assessment following the response format.
Be specific with numbers and timelines where possible.
If data is insufficient, clearly state assumptions."""

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]

        response = await llm.ainvoke(messages)
        content = response.content

        # Parse JSON with repair
        parsed = parse_llm_json(content)
        if not parsed:
            raise ValueError("Failed to parse Strategy Consultant response as JSON")

        # Save strategy as artifact
        ctx = SharedContext(session_id)
        artifact_id = ctx.save_json(
            parsed,
            created_by="strategy_consultant",
            description="Strategic assessment and scenarios",
            tags=["strategy", current_step_id],
        )

        # Build step result
        step_result = StepResult(
            step_id=current_step_id,
            agent="strategy_consultant",
            status="success",
            artifact_ids=[artifact_id],
            summary=parsed.get("strategic_assessment", {}).get("recommendation", "Strategy developed"),
            confidence=state.get("confidence", 0.75),
            metadata={
                "scenario_count": len(parsed.get("scenarios", [])),
                "option_count": len(parsed.get("strategic_options", [])),
                "risk_count": len(parsed.get("risk_matrix", [])),
            },
        )

        events.append(
            {"node": "strategy_consultant", "status": "complete",
             "message": f"Strategic assessment complete: {len(parsed.get('scenarios', []))} scenarios modeled",
             "data": {
                 "recommendation": parsed.get("strategic_assessment", {}).get("recommendation", ""),
                 "scenarios": len(parsed.get("scenarios", [])),
             }}
        )

        return {
            "step_results": [step_result],
            "artifact_summary": ctx.get_summary(),
            "stream_events": events,
        }

    except Exception as e:
        logger.error(f"[{session_id}] Strategy Consultant error: {e}")
        events.append(
            {"node": "strategy_consultant", "status": "error", "message": str(e), "data": None}
        )
        # Still produce a step_result so the router marks this step as done and moves on
        step_result = StepResult(
            step_id=current_step_id,
            agent="strategy_consultant",
            status="partial",
            artifact_ids=[],
            summary=f"Strategy analysis incomplete: {str(e)[:100]}",
            confidence=0.4,
            metadata={"error": str(e)[:200]},
        )
        return {
            "step_results": [step_result],
            "stream_events": events,
        }


def _build_strategic_context(state: BIState) -> str:
    """Build comprehensive context for the strategy consultant."""
    parts = []

    # Execution plan context
    plan = state.get("execution_plan")
    if plan:
        parts.append(f"Analysis intent: {plan.get('intent', 'unknown')}")
        parts.append(f"Complexity: {plan.get('complexity', 'unknown')}")
        parts.append(f"Reasoning: {plan.get('reasoning', '')}")

    # Analysis results
    analysis = state.get("analysis")
    if analysis:
        parts.append(f"\n## Analytical Results:")
        parts.append(f"Model: {analysis.get('model_used', 'unknown')}")
        parts.append(f"Confidence: {analysis.get('confidence', 0):.2f}")
        parts.append(f"Explanation: {analysis.get('explanation', '')}")
        parts.append(f"Key findings (top 5):")
        for i, result in enumerate(analysis.get("results", [])[:5], 1):
            parts.append(f"  {i}. {json.dumps(result, default=str)[:300]}")

    # Prior step results
    step_results = state.get("step_results", [])
    if step_results:
        parts.append(f"\n## Prior Agent Outputs ({len(step_results)} steps):")
        for sr in step_results:
            parts.append(f"  [{sr.get('agent')}] {sr.get('summary', '')} (conf: {sr.get('confidence', 0):.2f})")

    # Artifact summary
    artifacts = state.get("artifact_summary", {})
    if artifacts.get("artifacts"):
        parts.append(f"\n## Available Data Artifacts:")
        for a in artifacts["artifacts"]:
            parts.append(f"  - {a.get('description', '')} ({a.get('row_count', 0)} rows, by {a.get('created_by', '')})")

    # Confidence
    parts.append(f"\n## Overall Confidence: {state.get('confidence', 1.0):.2f}")

    return "\n".join(parts) if parts else "No prior analysis available. Base assessment on general knowledge and the user's question."
