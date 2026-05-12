"""Product Analyst node — interprets analytical results in business context.

The Product Analyst:
- Takes statistical outputs from the Data Scientist
- Interprets them in a business/product context
- Identifies actionable implications and trade-offs
- Generates specific, prioritized recommendations
- Understands product lifecycle, market dynamics, customer behavior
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

SYSTEM_PROMPT = """You are the Product Analyst agent in a multi-agent BI platform.

Your role is to INTERPRET analytical results in a business context. You receive statistical
outputs (association rules, forecasts, clusters, sentiment scores, price elasticities) and
translate them into actionable business intelligence.

## YOUR RESPONSIBILITIES:
1. Translate statistical metrics into business language (e.g., "lift of 3.2x" → "customers who buy X are 3.2x more likely to also buy Y")
2. Identify the TOP 3 most actionable insights from the data
3. Assess business impact (revenue, customer retention, operational efficiency)
4. Flag risks and caveats (statistical significance, data limitations)
5. Propose specific next steps with clear ownership and timeline
6. Wait for statistical significance data before making recommendations

## YOUR BOUNDARIES:
- You do NOT fetch data (that's the Data Engineer)
- You do NOT run models (that's the Data Scientist)
- You do NOT make strategic pivots (that's the Strategy Consultant)
- You FOCUS on tactical, implementable product/business actions

## RESPONSE FORMAT (JSON only):
{
  "interpretation": {
    "headline": "One-sentence key finding",
    "business_impact": "Estimated impact on revenue/costs/customers",
    "confidence_assessment": "How reliable is this finding and why"
  },
  "top_insights": [
    {
      "insight": "Clear business insight statement",
      "evidence": "Supporting data point",
      "action": "Specific recommended action",
      "priority": "high|medium|low",
      "effort": "low|medium|high",
      "expected_impact": "Quantified if possible"
    }
  ],
  "risks_and_caveats": ["List of limitations or risks"],
  "next_steps": [
    {"action": "Specific next step", "owner": "team/role", "timeline": "timeframe"}
  ]
}"""


async def product_analyst_node(state: BIState) -> dict:
    """Interpret analysis results and generate business recommendations."""
    session_id = state.get("session_id", "unknown")
    current_step_id = state.get("current_step_id", "")
    analysis = state.get("analysis")
    user_query = state.get("user_query", "")
    step_results = state.get("step_results", [])

    logger.info(f"[{session_id}] Product Analyst processing step: {current_step_id}")

    events: list[StreamEvent] = [
        {"node": "product_analyst", "status": "start",
         "message": "Interpreting results in business context...", "data": None}
    ]

    # Gather all available analysis context
    analysis_context = _build_analysis_context(analysis, step_results, state)

    if not analysis_context:
        events.append(
            {"node": "product_analyst", "status": "error",
             "message": "No analysis results to interpret", "data": None}
        )
        return {
            "errors": [ErrorEvent(
                node="product_analyst",
                error_type="no_analysis",
                message="Product Analyst received no analysis results to interpret",
                recoverable=False,
            )],
            "stream_events": events,
        }

    try:
        llm = get_llm("specialist", temperature=0.2, max_tokens=3000)

        prompt = f"""User question: {user_query}

Analysis results to interpret:
{analysis_context}

Overall pipeline confidence: {state.get('confidence', 1.0):.2f}

Provide your business interpretation following the response format."""

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]

        response = await llm.ainvoke(messages)
        content = response.content

        # Parse JSON with repair
        parsed = parse_llm_json(content)
        if not parsed:
            raise ValueError("Failed to parse Product Analyst response as JSON")

        # Save interpretation as artifact
        ctx = SharedContext(session_id)
        artifact_id = ctx.save_json(
            parsed,
            created_by="product_analyst",
            description="Business interpretation and recommendations",
            tags=["interpretation", current_step_id],
        )

        # Build step result
        step_result = StepResult(
            step_id=current_step_id,
            agent="product_analyst",
            status="success",
            artifact_ids=[artifact_id],
            summary=parsed.get("interpretation", {}).get("headline", "Analysis interpreted"),
            confidence=state.get("confidence", 0.8),
            metadata={
                "insight_count": len(parsed.get("top_insights", [])),
                "risk_count": len(parsed.get("risks_and_caveats", [])),
            },
        )

        events.append(
            {"node": "product_analyst", "status": "complete",
             "message": f"Interpretation complete: {len(parsed.get('top_insights', []))} insights",
             "data": {"headline": parsed.get("interpretation", {}).get("headline", ""),
                      "insight_count": len(parsed.get("top_insights", []))}}
        )

        return {
            "step_results": [step_result],
            "artifact_summary": ctx.get_summary(),
            "stream_events": events,
        }

    except Exception as e:
        logger.error(f"[{session_id}] Product Analyst error: {e}")
        events.append(
            {"node": "product_analyst", "status": "error", "message": str(e), "data": None}
        )
        step_result = StepResult(
            step_id=current_step_id,
            agent="product_analyst",
            status="partial",
            artifact_ids=[],
            summary=f"Interpretation incomplete: {str(e)[:100]}",
            confidence=0.4,
            metadata={"error": str(e)[:200]},
        )
        return {
            "step_results": [step_result],
            "stream_events": events,
        }


def _build_analysis_context(analysis: dict | None, step_results: list, state: BIState) -> str:
    """Build a comprehensive context string from all available analysis data."""
    parts = []

    if analysis:
        parts.append(f"Primary Analysis:")
        parts.append(f"  Type: {analysis.get('analysis_type', 'unknown')}")
        parts.append(f"  Model: {analysis.get('model_used', 'unknown')}")
        parts.append(f"  Confidence: {analysis.get('confidence', 0):.2f}")
        parts.append(f"  Explanation: {analysis.get('explanation', '')}")
        parts.append(f"  Results (top 10):")
        for i, result in enumerate(analysis.get("results", [])[:10], 1):
            parts.append(f"    {i}. {json.dumps(result, default=str)[:200]}")

    # Include context from prior step results
    if step_results:
        parts.append(f"\nPrior step results ({len(step_results)} steps):")
        for sr in step_results:
            parts.append(f"  - [{sr.get('agent')}] {sr.get('summary', '')} (confidence: {sr.get('confidence', 0):.2f})")

    return "\n".join(parts) if parts else ""
