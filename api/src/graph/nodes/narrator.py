"""Narrator node — synthesizes all agent outputs into a cohesive user-facing narrative.

Handles:
- Single-analysis narratives (backward compat)
- Multi-step synthesis (combining DE + DS + PA + SC outputs)
- Adaptive card types based on analysis domains
- Low-confidence caveats
- Fallback generation without LLM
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
from ..state import BIState, StreamEvent, NarrativeOut, InsightCard

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Narrator agent in a multi-agent BI platform. Your job is to
synthesize ALL outputs from the agent pipeline into a clear, actionable narrative for business users.

You will receive outputs from multiple agents:
- Data Engineer: raw data summaries
- Data Scientist: statistical models and results
- Product Analyst: business interpretations
- Strategy Consultant: strategic assessments and scenarios

You must produce a JSON response with:
{
  "summary": "2-3 sentence executive summary of the key finding",
  "insight_cards": [
    {
      "title": "Short headline (e.g., 'Bread + Peanut Butter: 3.2x lift')",
      "detail": "One paragraph explaining the insight clearly",
      "action": "Suggested business action",
      "card_type": "market_basket|huff_gravity|predictive|pricing|clustering|nlp|strategy|web_intel"
    }
  ],
  "actions": [
    {"label": "Action button text", "action_id": "action_identifier"}
  ]
}

Guidelines:
- Lead with the most impactful finding
- Use specific numbers (lift, confidence, market share %, forecast values)
- Suggest 3-5 concrete actions
- For low confidence results (< 0.85), lead with a caveat
- If multiple analysis types were run, create separate cards for each domain
- Maintain a professional but accessible tone — executives should understand it
- If strategy/scenario data is available, include a "Strategic Outlook" card"""


async def narrator_node(state: BIState) -> dict:
    """Synthesize all pipeline outputs into narrative and insight cards."""
    user_query = state.get("user_query", "")
    analysis = state.get("analysis")
    confidence = state.get("confidence", 1.0)
    session_id = state.get("session_id", "unknown")
    step_results = state.get("step_results", [])

    logger.info(f"[{session_id}] Narrator synthesizing {len(step_results)} step results")

    events: list[StreamEvent] = [
        {"node": "narrator", "status": "start",
         "message": "Composing final narrative...", "data": None}
    ]

    # Build comprehensive context from ALL pipeline outputs
    context = _build_comprehensive_context(state)

    if not context:
        narrative = _build_error_narrative("No analysis results available.")
        events.append(
            {"node": "narrator", "status": "complete", "message": "Narrative complete (no data)", "data": None}
        )
        return {"narrative": narrative, "stream_events": events}

    try:
        llm = get_llm("specialist", temperature=0.3, max_tokens=3000)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=context),
        ]

        response = await llm.ainvoke(messages)
        content = response.content

        # Parse JSON with repair
        parsed = parse_llm_json(content)
        if not parsed:
            raise ValueError("Failed to parse Narrator response as JSON")

        # Build insight cards
        insight_cards: list[InsightCard] = []
        for card_data in parsed.get("insight_cards", []):
            card_type = card_data.get("card_type", analysis.get("analysis_type", "general") if analysis else "general")

            insight_cards.append(InsightCard(
                card_type=card_type,
                title=card_data.get("title", "Insight"),
                summary=card_data.get("detail", ""),
                data={"results": analysis["results"][:5] if analysis else []},
                xai=_build_xai(analysis, step_results, confidence),
                actions=parsed.get("actions", [
                    {"label": "Export to CSV", "action_id": "export_csv"},
                    {"label": "Schedule Report", "action_id": "schedule_report"},
                    {"label": "Share with Team", "action_id": "share_team"},
                ]),
            ))

        narrative = NarrativeOut(
            summary=parsed.get("summary", "Analysis complete."),
            insight_cards=insight_cards,
            provenance=_build_provenance(analysis, step_results),
        )

        # Ensure confidence is reasonable — if we got to narrator, pipeline succeeded
        effective_confidence = confidence
        if effective_confidence <= 0 and (analysis or step_results):
            effective_confidence = max(0.6, analysis.get("confidence", 0.6) if analysis else 0.6)

        events.append(
            {"node": "narrator", "status": "complete",
             "message": f"Narrative synthesized ({len(insight_cards)} cards)",
             "data": {"card_count": len(insight_cards)}}
        )

        return {"narrative": narrative, "confidence": effective_confidence, "stream_events": events}

    except Exception as e:
        logger.error(f"[{session_id}] Narrator error: {e}")
        narrative = _build_fallback_narrative(analysis, step_results, confidence)
        events.append(
            {"node": "narrator", "status": "complete",
             "message": "Narrative complete (fallback)", "data": None}
        )
        return {"narrative": narrative, "stream_events": events}


def _build_comprehensive_context(state: BIState) -> str:
    """Build context combining all pipeline outputs."""
    parts = [f"User question: {state.get('user_query', '')}"]

    # Analysis results
    analysis = state.get("analysis")
    if analysis:
        parts.append(f"\n## Primary Analysis")
        parts.append(f"Type: {analysis.get('analysis_type', 'unknown')}")
        parts.append(f"Model: {analysis.get('model_used', 'unknown')}")
        parts.append(f"Confidence: {state.get('confidence', 1.0):.2f}")
        parts.append(f"Explanation: {analysis.get('explanation', '')}")
        parts.append("Top results:")
        for i, result in enumerate(analysis.get("results", [])[:10], 1):
            parts.append(f"  {i}. {json.dumps(result, default=str)[:250]}")

    # Step results from all agents
    step_results = state.get("step_results", [])
    if step_results:
        parts.append(f"\n## Agent Pipeline Results ({len(step_results)} steps):")
        for sr in step_results:
            parts.append(f"  [{sr.get('agent', '?')}] {sr.get('summary', '')} (confidence: {sr.get('confidence', 0):.2f})")

    # Load artifacts from product analyst and strategy consultant
    session_id = state.get("session_id", "")
    if session_id:
        try:
            ctx = SharedContext(session_id)
            pa_artifacts = ctx.list_artifacts(created_by="product_analyst")
            sc_artifacts = ctx.list_artifacts(created_by="strategy_consultant")

            if pa_artifacts:
                parts.append("\n## Product Analyst Interpretation:")
                for a in pa_artifacts[-1:]:
                    try:
                        data = ctx.load_json(a.artifact_id)
                        parts.append(json.dumps(data, default=str)[:2000])
                    except Exception:
                        pass

            if sc_artifacts:
                parts.append("\n## Strategy Consultant Assessment:")
                for a in sc_artifacts[-1:]:
                    try:
                        data = ctx.load_json(a.artifact_id)
                        parts.append(json.dumps(data, default=str)[:2000])
                    except Exception:
                        pass
        except Exception:
            pass

    # Confidence warning
    confidence = state.get("confidence", 1.0)
    if confidence < 0.85:
        parts.append(f"\nWARNING: Overall confidence is {confidence:.2f} (below 0.85). Lead with a caveat.")

    return "\n".join(parts) if len(parts) > 1 else ""


def _build_xai(analysis: dict | None, step_results: list, confidence: float) -> dict[str, Any]:
    """Build explainability metadata."""
    if analysis:
        return {
            "model": analysis.get("model_used", "Unknown"),
            "confidence": confidence,
            "parameters": analysis.get("parameters", {}),
            "explanation": analysis.get("explanation", ""),
            "provenance": _get_provenance_sources(analysis.get("analysis_type", "")),
            "pipeline_steps": len(step_results),
        }
    return {
        "model": "Multi-agent pipeline",
        "confidence": confidence,
        "parameters": {},
        "explanation": f"Synthesized from {len(step_results)} pipeline steps",
        "provenance": ["Multi-agent BI platform"],
        "pipeline_steps": len(step_results),
    }


def _build_provenance(analysis: dict | None, step_results: list) -> dict[str, Any]:
    """Build provenance information."""
    agents_involved = list(set(sr.get("agent", "") for sr in step_results))
    sources = []
    if analysis:
        sources = _get_provenance_sources(analysis.get("analysis_type", ""))
    return {
        "model": analysis.get("model_used", "Multi-agent") if analysis else "Multi-agent",
        "confidence": analysis.get("confidence", 0) if analysis else 0,
        "sources": sources,
        "agents_involved": agents_involved,
        "total_steps": len(step_results),
    }


def _get_provenance_sources(analysis_type: str) -> list[str]:
    """Return data source provenance based on analysis type."""
    sources_map = {
        "market_basket": [
            "Cube.js semantic layer (transactions cube)",
            "Instacart Online Grocery Shopping Dataset 2017",
        ],
        "huff_gravity": [
            "Cube.js semantic layer (stores, demand_grid, competitors cubes)",
            "US Census ACS 5-Year Estimates (2022)",
            "OpenStreetMap via Overpass API",
            "OSRM routing engine (drive-time matrix)",
        ],
        "demand_forecast": ["Cube.js semantic layer", "Holt-Winters time-series model"],
        "anomaly_detection": ["Cube.js semantic layer", "Rolling Z-Score detector"],
        "clustering": ["Cube.js semantic layer", "Scikit-learn clustering"],
        "nlp_analysis": ["Web scraping / external sources", "TextBlob / NMF models"],
        "pricing": ["Cube.js semantic layer", "Price elasticity models"],
        "custom_analysis": ["Cube.js semantic layer", "Python sandbox execution"],
    }
    return sources_map.get(analysis_type, ["Cube.js semantic layer"])


def _build_error_narrative(message: str) -> NarrativeOut:
    """Build narrative for error case."""
    return NarrativeOut(
        summary=message,
        insight_cards=[InsightCard(
            card_type="error",
            title="Analysis Unavailable",
            summary=message,
            data={},
            xai={"model": "N/A", "confidence": 0, "parameters": {}, "explanation": message, "provenance": []},
            actions=[],
        )],
        provenance={"model": "N/A", "confidence": 0, "sources": []},
    )


def _build_fallback_narrative(
    analysis: dict | None, step_results: list, confidence: float
) -> NarrativeOut:
    """Build a fallback narrative without LLM when LLM fails."""
    if not analysis:
        # Try to build from step results alone
        if step_results:
            summary = f"Pipeline completed {len(step_results)} steps. "
            summary += "; ".join(sr.get("summary", "") for sr in step_results[-3:])
            return NarrativeOut(
                summary=summary[:200],
                insight_cards=[InsightCard(
                    card_type="general",
                    title="Pipeline Complete",
                    summary=summary[:200],
                    data={"step_results": [{"agent": sr.get("agent"), "summary": sr.get("summary")} for sr in step_results]},
                    xai={"model": "Multi-agent", "confidence": confidence, "parameters": {}, "explanation": "", "provenance": []},
                    actions=[{"label": "Export to CSV", "action_id": "export_csv"}],
                )],
                provenance={"model": "Multi-agent", "confidence": confidence, "sources": []},
            )
        return _build_error_narrative("No results available.")

    results = analysis.get("results", [])
    analysis_type = analysis.get("analysis_type", "unknown")

    if analysis_type == "market_basket" and results:
        top = results[0]
        summary = (
            f"Found {len(results)} product associations. "
            f"Top: {top.get('antecedents', [])} → {top.get('consequents', [])} "
            f"with {top.get('lift', 0):.1f}x lift."
        )
        title = f"{' + '.join(top.get('antecedents', []))}: {top.get('lift', 0):.1f}x lift"
    elif analysis_type == "huff_gravity" and results:
        top = results[0]
        summary = (
            f"Identified {len(results)} candidate locations. "
            f"Top: {top.get('location', 'Unknown')} with "
            f"{top.get('projected_new_share_pct', 0):.1f}% projected market share."
        )
        title = f"Top location: {top.get('location', 'Unknown')}"
    elif results:
        summary = f"Analysis ({analysis_type}) complete with {len(results)} results. Confidence: {confidence:.0%}."
        title = f"Analysis Complete: {analysis.get('model_used', analysis_type)}"
    else:
        summary = "Analysis complete but no significant results found."
        title = "No Significant Results"

    cards = [InsightCard(
        card_type=analysis_type,
        title=title,
        summary=summary,
        data={"results": results[:5]},
        xai=_build_xai(analysis, step_results, confidence),
        actions=[
            {"label": "Export to CSV", "action_id": "export_csv"},
            {"label": "Schedule Report", "action_id": "schedule_report"},
            {"label": "Share with Team", "action_id": "share_team"},
        ],
    )]

    return NarrativeOut(
        summary=summary,
        insight_cards=cards,
        provenance=_build_provenance(analysis, step_results),
    )
