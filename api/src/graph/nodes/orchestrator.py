"""Orchestrator node — multi-intent classification, DAG planning, dependency ordering.

The orchestrator is the brain of the system. It:
1. Classifies the user query into one or more intents
2. Produces a multi-step execution DAG (Directed Acyclic Graph)
3. Each step specifies: which agent, which tool, what dependencies, what inputs
4. The router node then uses this DAG to dispatch work in dependency order
"""

from __future__ import annotations

import json
import logging
from ...json_repair import parse_llm_json

from langchain_core.messages import HumanMessage, SystemMessage

from ...settings import settings
from ...llm import get_llm
from ..state import BIState, StreamEvent, ErrorEvent, ExecutionPlan, PlanStep, MetricSpec

logger = logging.getLogger(__name__)

# Metrics defined in the Cube semantic layer (source of truth for guardrail)
DEFINED_METRICS = [
    "basket_count", "units_sold", "revenue", "reorder_rate",
    "avg_basket_size", "store_count", "total_floor_area",
    "avg_attraction_weight", "product_count", "total_population",
    "avg_median_income", "tract_count", "competitor_count",
    "total_land_area",
]

SYSTEM_PROMPT = """You are the Orchestrator agent in an advanced multi-agent Business Intelligence platform.

Your job is to:
1. Classify the user's question into one or more intents
2. Build a multi-step execution DAG (Directed Acyclic Graph) of tasks
3. Each task specifies: which agent handles it, which tool to use, what it depends on

## AVAILABLE INTENTS (classify into one PRIMARY + zero or more SUB-INTENTS):
- "market_basket": Product affinity, cross-selling, association rules, basket composition
- "huff_gravity": Store location, site selection, market share, trade area, cannibalization
- "predictive": Demand forecasting, churn prediction, propensity scoring, time-series analysis
- "pricing": Price elasticity, dynamic pricing, bundle optimization, markdown timing, competitive pricing
- "clustering": Customer segmentation, store clustering, RFM analysis, cohort analysis
- "nlp_sentiment": Sentiment analysis, topic modeling, review analysis, brand monitoring, text comparison
- "web_intel": Competitor intelligence, web scraping, patent/trademark tracking, social media trends
- "supply_chain": Logistics, inventory optimization, supplier risk, lead time, routing
- "geo_expansion": New market entry, cannibalization modeling, population analysis, location scoring
- "digital_analytics": Website/app metrics, funnel analysis, A/B testing, feature adoption
- "strategy_scenario": What-if analysis, stress testing, M&A assessment, disruption response

## AVAILABLE AGENTS:
- "data_engineer": Fetches data from Cube.js semantic layer (internal data) and simple external API calls
- "deep_research": Autonomous web intelligence agent — performs iterative search→scrape→synthesize cycles for competitor intel, news, trends, market research. Use this for ANY task requiring web search, news gathering, competitor monitoring, or external intelligence.
- "data_scientist": Runs statistical/ML models (time-series, clustering, NLP, market basket, Huff gravity, pricing models, Python sandbox)
- "product_analyst": Interprets analytical results in business context, identifies actionable implications
- "strategy_consultant": Handles what-if scenarios, competitive response, edge cases, financial stress tests

## AVAILABLE TOOLS per agent:
### Data Engineer tools:
- "cube_query": Query internal data via Cube.js semantic layer
- "api_call": Call external APIs (OSRM routing, financial data)

### Deep Research tools:
- "web_search": Multi-engine web search (Google, Brave, DuckDuckGo) with iterative refinement
- "deep_research": Full research cycle — plan queries, search, scrape top results, synthesize findings, validate across sources. Use this for competitor intel, market research, news analysis, trend detection, patent tracking, social media monitoring.
- "news_fetch": Fetch and analyze recent news via Google News RSS + NewsAPI
- "trends_fetch": Track search trends and emerging topics

### Data Scientist tools:
- "market_basket": FP-Growth association rules
- "huff_gravity": Huff gravity model for site selection
- "time_series": Demand forecasting, anomaly detection, decomposition
- "clustering": K-Means, DBSCAN, RFM segmentation
- "nlp_analysis": Sentiment analysis, topic modeling, keyword extraction
- "price_elasticity": Price elasticity estimation, bundle optimization, markdown timing
- "python_sandbox": Execute custom Python code for specialized analyses

### Product Analyst tools:
- "business_interpretation": Interpret statistical results in business context
- "action_planning": Generate actionable recommendations from data

### Strategy Consultant tools:
- "scenario_analysis": What-if modeling and stress testing
- "competitive_strategy": Competitive response planning
- "risk_assessment": Risk evaluation and mitigation planning

## AVAILABLE CUBE DATA (internal data accessible via cube_query):
Cubes: transactions, stores, products, demand_grid, competitors, daily_sales, reviews, customer_transactions
- transactions: order_id, product_name, department, aisle, order_dow (for market basket analysis)
- stores: store_id, name, lat, lon, floor_area_sqft, attraction_weight, region
- products: product_id, product_name, department, aisle
- demand_grid: geoid, population, median_income, centroid_lat, centroid_lon
- competitors: osm_id, name, lat, lon, brand
- daily_sales: date, value, units_sold, revenue, order_count (365 days of time-series data — USE THIS for demand forecasting, anomaly detection, time-series analysis)
- reviews: review_id, product, text, rating, author, date (200 customer reviews — USE THIS for NLP/sentiment/topic modeling)
- customer_transactions: customer_id, date, amount, order_id, channel, category (8300 transactions for 500 customers — USE THIS for churn analysis, RFM segmentation, customer behavior)

Measures: basket_count, units_sold, revenue, reorder_rate, avg_basket_size, store_count, total_floor_area, avg_attraction_weight, product_count, total_population, avg_median_income, tract_count, competitor_count, total_land_area

## DAG CONSTRUCTION RULES:
1. Each step must have a unique step_id (e.g., "de_1", "ds_1", "pa_1", "sc_1")
2. Prefix convention: "de_" = data_engineer, "ds_" = data_scientist, "pa_" = product_analyst, "sc_" = strategy_consultant
3. depends_on lists step_ids that MUST complete before this step can start
4. Steps with no dependencies (or whose dependencies are all satisfied) can run in parallel
5. Data fetching (data_engineer) should generally come before analysis (data_scientist)
6. Interpretation (product_analyst) should come after analysis
7. Strategy steps should come last, after all data and analysis is ready
8. For complex queries, create 4-8 steps. For simple queries, 2-3 steps suffice.

## RESPONSE FORMAT (JSON only, no markdown):
{
  "intent": "<primary intent>",
  "sub_intents": ["<optional secondary intents>"],
  "complexity": "simple|moderate|complex",
  "reasoning": "<brief explanation of classification and plan>",
  "steps": [
    {
      "step_id": "de_1",
      "agent": "data_engineer",
      "tool": "cube_query",
      "description": "Fetch transaction data for market basket analysis",
      "depends_on": [],
      "inputs": {"cube": "transactions", "measures": [...], "dimensions": [...]},
      "priority": 1
    }
  ],
  "metric_spec": {"cube": "...", "measures": [...], "dimensions": [...], "filters": {}, "time_dimension": null}
}

## HANDLING VAGUE OR CONVERSATIONAL INPUTS:
If the user sends a greeting ("hi", "hello"), a vague question ("what should I do?", "help me"),
or anything too broad to classify into a specific intent, classify as "conversational" intent.
In the reasoning field, write a FRIENDLY, HELPFUL response that:
1. Greets back warmly if they said hello
2. Acknowledges what they asked
3. Asks a clarifying question about their specific business need
4. Offers 3-4 example questions they could ask, organized by category

Example reasoning for "hi":
"Hello! I'm your BI intelligence assistant. I can help with:\n• Product analytics: 'What products are bought together?'\n• Location strategy: 'Where should we open a new store?'\n• Forecasting: 'What's the demand forecast for next quarter?'\n• Competitor intel: 'What are competitors doing in our space?'\n\nWhat business question can I help you with?"

## GUARDRAIL:
If the user asks about a metric NOT available in the Cube measures list AND that cannot be computed from external data via web scraping or statistical modeling, classify as "unknown" intent and explain what IS available. However, if the metric CAN be derived (e.g., "churn" can be computed from transaction recency patterns), proceed with a plan that derives it."""


async def orchestrator_node(state: BIState) -> dict:
    """Classify user query and produce execution DAG."""
    query = state["user_query"]
    session_id = state.get("session_id", "unknown")

    logger.info(f"[{session_id}] Orchestrator processing: {query[:100]}")

    events: list[StreamEvent] = [
        {"node": "orchestrator", "status": "start", "message": "Analyzing query and building execution plan...", "data": None}
    ]

    # Call LLM for intent classification and DAG planning
    llm = get_llm("orchestrator", temperature=0.0, max_tokens=4096)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=query),
    ]

    try:
        response = await llm.ainvoke(messages)
        content = response.content

        # Parse JSON with repair (handles Gemini's formatting quirks)
        parsed = parse_llm_json(content)
        if not parsed:
            raise json.JSONDecodeError("Failed to parse orchestrator response", content[:100], 0)

        intent = parsed.get("intent", "unknown")
        sub_intents = parsed.get("sub_intents", [])
        complexity = parsed.get("complexity", "moderate")
        reasoning = parsed.get("reasoning", "")
        steps_raw = parsed.get("steps", [])
        metric_spec_raw = parsed.get("metric_spec")

        # Validate intent
        valid_intents = {
            "market_basket", "huff_gravity", "predictive", "pricing",
            "clustering", "nlp_sentiment", "web_intel", "supply_chain",
            "geo_expansion", "digital_analytics", "strategy_scenario",
            "conversational", "unknown",
        }
        if intent not in valid_intents:
            intent = "unknown"

        # Build typed plan steps
        steps: list[PlanStep] = []
        for step in steps_raw:
            steps.append(PlanStep(
                step_id=step.get("step_id", f"step_{len(steps)}"),
                agent=step.get("agent", "data_engineer"),
                tool=step.get("tool", "cube_query"),
                description=step.get("description", ""),
                depends_on=step.get("depends_on", []),
                inputs=step.get("inputs", {}),
                priority=step.get("priority", 5),
            ))

        # Build execution plan
        execution_plan = ExecutionPlan(
            intent=intent,
            sub_intents=sub_intents,
            steps=steps,
            reasoning=reasoning,
            complexity=complexity,
            estimated_agents=list(set(s["agent"] for s in steps)),
        )

        # Build metric spec for backward compat
        metric_spec: MetricSpec | None = None
        if metric_spec_raw and intent != "unknown":
            metric_spec = MetricSpec(
                cube=metric_spec_raw.get("cube", "transactions"),
                measures=metric_spec_raw.get("measures", []),
                dimensions=metric_spec_raw.get("dimensions", []),
                filters=metric_spec_raw.get("filters", {}),
                time_dimension=metric_spec_raw.get("time_dimension"),
            )

        # Handle conversational intent — friendly response, no pipeline needed
        errors: list[ErrorEvent] = []
        confidence = 1.0
        if intent == "conversational":
            # Return a friendly narrative directly
            from ..state import NarrativeOut, InsightCard
            friendly_message = reasoning  # The LLM put the friendly response in reasoning
            events.append(
                {"node": "orchestrator", "status": "complete",
                 "message": "Conversational response",
                 "data": {"intent": "conversational"}}
            )
            return {
                "execution_plan": None,
                "intent": "conversational",
                "metric_spec": None,
                "narrative": NarrativeOut(
                    summary=friendly_message,
                    insight_cards=[InsightCard(
                        card_type="conversational",
                        title="How can I help?",
                        summary=friendly_message,
                        data={},
                        xai={"model": "Orchestrator", "confidence": 1.0, "parameters": {}, "explanation": "Conversational response", "provenance": []},
                        actions=[
                            {"label": "Products bought together", "action_id": "market_basket"},
                            {"label": "Where to open a store", "action_id": "huff_gravity"},
                            {"label": "Demand forecast", "action_id": "predictive"},
                            {"label": "Competitor intelligence", "action_id": "web_intel"},
                        ],
                    )],
                    provenance={"model": "Orchestrator", "confidence": 1.0, "sources": []},
                ),
                "errors": [],
                "confidence": 1.0,
                "stream_events": events,
            }

        # Handle unknown intent as error
        if intent == "unknown":
            errors.append(ErrorEvent(
                node="orchestrator",
                error_type="undefined_metric",
                message=(
                    f"{reasoning}. "
                    f"Available internal metrics: {', '.join(DEFINED_METRICS)}. "
                    f"The system can also derive insights via web scraping, "
                    f"NLP analysis, and statistical modeling."
                ),
                recoverable=False,
            ))
            confidence = 0.0

        events.append(
            {"node": "orchestrator", "status": "complete",
             "message": f"Plan ready: {intent} ({complexity}, {len(steps)} steps)",
             "data": {"intent": intent, "complexity": complexity, "step_count": len(steps),
                      "agents": list(set(s["agent"] for s in steps))}}
        )

        return {
            "execution_plan": execution_plan,
            "intent": intent,
            "metric_spec": metric_spec,
            "errors": errors,
            "confidence": confidence,
            "stream_events": events,
        }

    except (json.JSONDecodeError, KeyError) as e:
        logger.error(f"[{session_id}] Orchestrator parse error: {e}")
        events.append(
            {"node": "orchestrator", "status": "error", "message": str(e), "data": None}
        )
        return {
            "execution_plan": None,
            "intent": "unknown",
            "metric_spec": None,
            "errors": [ErrorEvent(
                node="orchestrator",
                error_type="parse_error",
                message=f"Failed to parse orchestrator response: {e}",
                recoverable=False,
            )],
            "confidence": 0.0,
            "stream_events": events,
        }
    except Exception as e:
        logger.error(f"[{session_id}] Orchestrator error: {e}")
        events.append(
            {"node": "orchestrator", "status": "error", "message": str(e), "data": None}
        )
        return {
            "execution_plan": None,
            "intent": "unknown",
            "metric_spec": None,
            "errors": [ErrorEvent(
                node="orchestrator",
                error_type="llm_error",
                message=f"Orchestrator LLM call failed: {e}",
                recoverable=False,
            )],
            "confidence": 0.0,
            "stream_events": events,
        }
