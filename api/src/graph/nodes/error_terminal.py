"""Error terminal node — formats guardrail and error messages for the UI."""

from __future__ import annotations

import logging

from ..state import BIState, StreamEvent, NarrativeOut, InsightCard, StepResult

logger = logging.getLogger(__name__)

# Canonical list of defined metrics for the guardrail message
DEFINED_METRICS = [
    "revenue", "units_sold", "basket_count", "reorder_rate",
    "avg_basket_size", "store_count", "total_floor_area",
    "avg_attraction_weight", "product_count", "total_population",
    "avg_median_income", "tract_count", "competitor_count",
    "total_land_area",
]

# Extended capabilities beyond Cube metrics
EXTENDED_CAPABILITIES = [
    "Web scraping (competitor prices, reviews, job postings)",
    "News and trend analysis",
    "Time-series forecasting and anomaly detection",
    "Customer/store clustering and segmentation",
    "NLP sentiment analysis and topic modeling",
    "Price elasticity and dynamic pricing",
    "What-if scenario analysis",
]


async def error_terminal_node(state: BIState) -> dict:
    """Format error/guardrail messages into a structured response."""
    errors = state.get("errors", [])
    session_id = state.get("session_id", "unknown")

    logger.warning(f"[{session_id}] Error terminal: {len(errors)} error(s)")

    events: list[StreamEvent] = [
        {"node": "error_terminal", "status": "start",
         "message": "Processing error...", "data": None}
    ]

    # Determine primary error
    if errors:
        primary_error = errors[-1]  # Most recent error
        error_type = primary_error.get("error_type", "unknown")
        error_message = primary_error.get("message", "An unknown error occurred.")
    else:
        error_type = "unknown"
        error_message = "An unexpected error occurred in the pipeline."

    # Build appropriate error card
    if error_type == "undefined_metric":
        title = "Metric Not Available"
        summary = error_message
        card_data = {
            "defined_metrics": DEFINED_METRICS,
            "extended_capabilities": EXTENDED_CAPABILITIES,
            "error_type": "guardrail",
        }
    elif error_type == "empty_result":
        title = "No Data Available"
        summary = error_message
        card_data = {"error_type": "data_unavailable"}
    else:
        title = "Pipeline Error"
        summary = error_message
        card_data = {"error_type": error_type}

    insight_card = InsightCard(
        card_type="error",
        title=title,
        summary=summary,
        data=card_data,
        xai={
            "model": "N/A",
            "confidence": 0.0,
            "parameters": {},
            "explanation": f"Error in node: {primary_error.get('node', 'unknown') if errors else 'unknown'}",
            "provenance": [],
        },
        actions=[],  # No actions on error cards
    )

    narrative = NarrativeOut(
        summary=summary,
        insight_cards=[insight_card],
        provenance={"model": "N/A", "confidence": 0.0, "sources": []},
    )

    events.append(
        {"node": "error_terminal", "status": "complete",
         "message": f"Error formatted: {error_type}",
         "data": {"error_type": error_type}}
    )

    return {
        "narrative": narrative,
        "confidence": 0.0,
        "stream_events": events,
    }
