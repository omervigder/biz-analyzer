"""Bottom Line agent — executive-grade instant answer synthesis.

This agent produces:
1. A single-sentence executive answer (the "bottom line")
2. The key number/metric that matters most
3. A confidence-rated recommendation with full reasoning
4. Every claim backed by a source reference from the pipeline
"""

from __future__ import annotations

import json
from ...json_repair import parse_llm_json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ...settings import settings
from ...llm import get_llm
from ...shared_context import SharedContext
from ..state import BIState, StreamEvent, StepResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Bottom Line agent. Your audience is C-level executives who want
the answer in 10 seconds or less.

You receive the full analytical pipeline output and must distill it into:

## RESPONSE FORMAT (JSON only):
{
  "bottom_line": "ONE sentence that directly answers the user's question. Be specific with numbers.",
  "key_metric": {
    "label": "The most important number (e.g., '7.38x lift', '23% market share')",
    "value": "The number",
    "context": "What this means in plain English"
  },
  "confidence_level": "high|medium|low",
  "executive_recommendation": "2-3 sentences: what to DO based on this data. Be decisive.",
  "supporting_evidence": [
    {
      "claim": "Each specific claim in the recommendation",
      "evidence": "The data point that supports it",
      "source": "Where this data came from (model name, data source)",
      "confidence": "high|medium|low"
    }
  ],
  "risks": ["1-2 sentence risk/caveat if applicable"],
  "next_action": {
    "what": "The single most important next step",
    "who": "Who should own it",
    "urgency": "immediate|this_week|this_month"
  },
  "visualization_hints": {
    "primary_chart": "bar|scatter|line|heatmap|radar|pie|kpi",
    "chart_data": [{"label": "...", "value": 0}],
    "x_axis": "label for x",
    "y_axis": "label for y",
    "title": "Chart title"
  }
}

RULES:
- NEVER be vague. Give specific numbers, specific products, specific actions.
- If confidence is low, SAY SO upfront.
- Every claim in supporting_evidence MUST reference the actual data/model that produced it.
- The bottom_line should be something an executive can act on immediately.
- Include visualization_hints so the UI can render the most impactful chart."""


async def bottom_line_node(state: BIState) -> dict:
    """Produce the executive bottom-line answer."""
    session_id = state.get("session_id", "unknown")
    user_query = state.get("user_query", "")
    analysis = state.get("analysis")
    step_results = state.get("step_results", [])
    confidence = state.get("confidence", 1.0)

    logger.info(f"[{session_id}] Bottom Line agent synthesizing executive answer")

    events: list[StreamEvent] = [
        {"node": "bottom_line", "status": "start",
         "message": "Generating executive summary...", "data": None}
    ]

    # Build context from all pipeline outputs
    context = _build_executive_context(state)

    try:
        llm = get_llm("specialist", temperature=0.1, max_tokens=3000)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=context),
        ]

        response = await llm.ainvoke(messages)
        content = response.content

        # Parse JSON with repair
        parsed = parse_llm_json(content)
        if not parsed:
            raise ValueError("Failed to parse LLM response as JSON")

        # Save as artifact
        ctx = SharedContext(session_id)
        artifact_id = ctx.save_json(
            parsed,
            created_by="bottom_line",
            description="Executive bottom line and recommendations",
            tags=["executive", "bottom_line"],
        )

        step_result = StepResult(
            step_id="bottom_line",
            agent="bottom_line",
            status="success",
            artifact_ids=[artifact_id],
            summary=parsed.get("bottom_line", "Analysis complete"),
            confidence=confidence,
            metadata={
                "key_metric": parsed.get("key_metric", {}),
                "confidence_level": parsed.get("confidence_level", "medium"),
                "visualization_hints": parsed.get("visualization_hints", {}),
            },
        )

        events.append(
            {"node": "bottom_line", "status": "complete",
             "message": parsed.get("bottom_line", "Executive summary ready"),
             "data": parsed}
        )

        return {
            "step_results": [step_result],
            "artifact_summary": ctx.get_summary(),
            "stream_events": events,
        }

    except Exception as e:
        logger.error(f"[{session_id}] Bottom Line error: {e}")
        events.append(
            {"node": "bottom_line", "status": "error", "message": str(e), "data": None}
        )
        return {"stream_events": events}


def _build_executive_context(state: BIState) -> str:
    """Build concise context for the executive summary."""
    parts = [f"User question: {state.get('user_query', '')}"]

    analysis = state.get("analysis")
    if analysis:
        parts.append(f"\nAnalysis: {analysis.get('analysis_type', '')}")
        parts.append(f"Model: {analysis.get('model_used', '')}")
        parts.append(f"Confidence: {state.get('confidence', 0):.0%}")
        parts.append(f"Explanation: {analysis.get('explanation', '')}")
        parts.append("Results:")
        for i, r in enumerate(analysis.get("results", [])[:10], 1):
            parts.append(f"  {i}. {json.dumps(r, default=str)[:200]}")

    step_results = state.get("step_results", [])
    if step_results:
        parts.append(f"\nPipeline steps ({len(step_results)}):")
        for sr in step_results:
            parts.append(f"  [{sr.get('agent')}] {sr.get('summary', '')}")

    # Load product analyst interpretation if available
    session_id = state.get("session_id", "")
    if session_id:
        try:
            ctx = SharedContext(session_id)
            for a in ctx.list_artifacts(created_by="product_analyst")[-1:]:
                data = ctx.load_json(a.artifact_id)
                parts.append(f"\nProduct Analyst: {json.dumps(data, default=str)[:1500]}")
        except Exception:
            pass

    return "\n".join(parts)
