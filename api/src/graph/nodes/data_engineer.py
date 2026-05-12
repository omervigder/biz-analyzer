"""Data Engineer node — LLM-driven tool selection for data fetching.

The Data Engineer handles all data acquisition:
- Internal data via Cube.js semantic layer
- External data via web scraping
- News and trend data via APIs
- Saves results as artifacts in shared context
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ...settings import settings
from ...llm import get_llm
from ...shared_context import SharedContext
from ...tools.cube import cube_query
from ...tools.osrm import get_drive_time_matrix
from ...tools.web_scraper import web_scrape, multi_scrape
from ...tools.news_api import fetch_news, fetch_trends, fetch_financial_news
from ..state import BIState, StreamEvent, ErrorEvent, StepResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Data Engineer agent in a multi-agent BI platform.

Your role is EXCLUSIVELY data acquisition. You fetch, clean, and prepare data.
You do NOT analyze, interpret, or make business decisions.

Given a task description and tool name, produce the exact parameters needed to call that tool.

## TOOLS YOU CAN USE:

### cube_query — Query internal data
Parameters: {"cube": str, "measures": [str], "dimensions": [str], "filters": {dim: value}, "limit": int}
Available cubes: transactions, stores, products, demand_grid, competitors, daily_sales, reviews, customer_transactions
- transactions: order_id, product_name, department, aisle, order_dow
- stores: store_id, name, lat, lon, floor_area_sqft, attraction_weight, region
- demand_grid: geoid, population, median_income, centroid_lat, centroid_lon
- competitors: osm_id, name, lat, lon, brand
- daily_sales: date, value, units_sold, revenue, order_count (time-series, 365 days)
- reviews: review_id, product, text, rating, author, date (customer reviews)
- customer_transactions: customer_id, date, amount, order_id, channel, category (RFM/churn)

### web_scrape — Scrape web pages
Parameters: {"url": str, "extraction_mode": "auto|prices|reviews|jobs|articles"}

### news_fetch — Fetch news articles
Parameters: {"query": str, "category": "business|technology|world", "days_back": int}

### trends_fetch — Fetch search trends
Parameters: {"keywords": [str], "geo": "US"}

### financial_news — Fetch financial/market news
Parameters: {"symbols": [str], "topics": [str]}

## RESPONSE FORMAT (JSON only):
{
  "tool_calls": [
    {"tool": "cube_query", "params": {...}},
    {"tool": "web_scrape", "params": {...}}
  ],
  "reasoning": "Brief explanation of data strategy"
}

If multiple data sources are needed, include multiple tool_calls. They will be executed in parallel."""


async def data_engineer_node(state: BIState) -> dict:
    """Execute data fetching for the current plan step."""
    session_id = state.get("session_id", "unknown")
    current_step_id = state.get("current_step_id", "")
    execution_plan = state.get("execution_plan")
    intent = state.get("intent", "unknown")

    logger.info(f"[{session_id}] Data Engineer processing step: {current_step_id}")

    events: list[StreamEvent] = [
        {"node": "data_engineer", "status": "start",
         "message": f"Fetching data (step: {current_step_id})...", "data": None}
    ]

    # Find the current step from the execution plan
    current_step = None
    if execution_plan and execution_plan.get("steps"):
        for step in execution_plan["steps"]:
            if step["step_id"] == current_step_id:
                current_step = step
                break

    try:
        ctx = SharedContext(session_id)

        if current_step:
            # Use step inputs to determine what to fetch
            raw_data = await _execute_step(current_step, state, ctx)
        else:
            # Fallback: use legacy intent-based routing
            raw_data = await _legacy_fetch(intent, state, ctx)

        if not raw_data:
            events.append(
                {"node": "data_engineer", "status": "error",
                 "message": "No data returned", "data": None}
            )
            return {
                "raw_data": None,
                "errors": [ErrorEvent(
                    node="data_engineer",
                    error_type="empty_result",
                    message="Data Engineer returned no data for the requested query.",
                    recoverable=False,
                )],
                "stream_events": events,
            }

        # Save to shared context
        artifact_id = ctx.save_json(
            raw_data,
            created_by="data_engineer",
            description=current_step["description"] if current_step else f"Data for {intent}",
            tags=[intent, current_step_id] if current_step_id else [intent],
        )

        # Build step result
        step_result = StepResult(
            step_id=current_step_id,
            agent="data_engineer",
            status="success",
            artifact_ids=[artifact_id],
            summary=f"Fetched data: {list(raw_data.keys()) if isinstance(raw_data, dict) else 'list'}",
            confidence=0.95,
            metadata={"row_count": _count_rows(raw_data)},
        )

        events.append(
            {"node": "data_engineer", "status": "complete",
             "message": f"Data fetched successfully (artifact: {artifact_id})",
             "data": {"artifact_id": artifact_id, "keys": list(raw_data.keys()) if isinstance(raw_data, dict) else []}}
        )

        return {
            "raw_data": raw_data,
            "step_results": [step_result],
            "artifact_summary": ctx.get_summary(),
            "stream_events": events,
        }

    except Exception as e:
        logger.error(f"[{session_id}] Data Engineer error: {e}")
        events.append(
            {"node": "data_engineer", "status": "error", "message": str(e), "data": None}
        )
        return {
            "raw_data": None,
            "errors": [ErrorEvent(
                node="data_engineer",
                error_type="fetch_error",
                message=f"Data fetch failed: {e}",
                recoverable=False,
            )],
            "stream_events": events,
        }


async def _execute_step(step: dict, state: BIState, ctx: SharedContext) -> dict[str, Any] | None:
    """Execute a specific plan step using its tool and inputs."""
    tool = step.get("tool", "cube_query")
    inputs = step.get("inputs", {})
    description = step.get("description", "")

    logger.info(f"Executing DE step: tool={tool}, inputs={list(inputs.keys())}")

    if tool == "cube_query":
        return await _execute_cube_query(inputs)
    elif tool == "web_scrape":
        return await _execute_web_scrape(inputs, description, state)
    elif tool == "news_fetch":
        return await _execute_news_fetch(inputs, description)
    elif tool == "api_call":
        return await _execute_api_call(inputs, description, state)
    else:
        # Use LLM to determine the right data fetching approach
        return await _llm_driven_fetch(tool, inputs, description, state)


async def _execute_cube_query(inputs: dict) -> dict[str, Any] | None:
    """Execute a Cube.js query from step inputs."""
    cube = inputs.get("cube", "transactions")
    measures = inputs.get("measures", [])
    dimensions = inputs.get("dimensions", [])
    filters = inputs.get("filters", {})
    limit = inputs.get("limit", 50000)
    time_dimension = inputs.get("time_dimension")

    # Smart cube routing: map intent-derived cube names to available data
    cube_aliases = {
        "sales": "daily_sales",
        "daily_sales": "daily_sales",
        "time_series": "daily_sales",
        "forecast": "daily_sales",
        "demand": "daily_sales",
        "reviews": "reviews",
        "feedback": "reviews",
        "customer_reviews": "reviews",
        "customers": "customer_transactions",
        "customer_transactions": "customer_transactions",
        "churn": "customer_transactions",
        "rfm": "customer_transactions",
    }
    effective_cube = cube_aliases.get(cube.lower(), cube)

    result = await cube_query(
        cube=effective_cube,
        measures=measures,
        dimensions=dimensions,
        filters=filters,
        time_dimension=time_dimension,
        limit=limit,
    )

    if not result or "data" not in result:
        return None

    data = result["data"]

    # For market basket: reshape into baskets if this is transaction data
    dims_str = str(dimensions).lower()
    if effective_cube == "transactions" or "order_id" in dims_str or "product_name" in dims_str:
        # Check if data contains order/product fields (even with prefixes)
        if data:
            sample_keys = str(list(data[0].keys())).lower()
            if "order_id" in sample_keys and "product_name" in sample_keys:
                return _reshape_to_baskets(data, effective_cube)

    # For Huff: fetch additional OSRM data if stores + demand_grid
    if effective_cube == "stores" and "lat" in str(dimensions):
        return {"stores": data, "source": "cube_query"}

    # For time-series data: return with proper structure
    if effective_cube == "daily_sales":
        return {"data": data, "time_series": data, "source": "cube_query", "cube": "daily_sales", "row_count": len(data)}

    # For reviews/NLP: return with texts field
    if effective_cube == "reviews":
        return {"data": data, "texts": [r.get("text", "") for r in data if r.get("text")], "source": "cube_query", "cube": "reviews", "row_count": len(data)}

    # For customer transactions: return for RFM/churn
    if effective_cube == "customer_transactions":
        return {"data": data, "source": "cube_query", "cube": "customer_transactions", "row_count": len(data)}

    return {"data": data, "source": "cube_query", "cube": effective_cube, "row_count": len(data)}


async def _execute_web_scrape(inputs: dict, description: str, state: BIState) -> dict[str, Any] | None:
    """Execute web scraping from step inputs."""
    url = inputs.get("url", "")
    urls = inputs.get("urls", [])
    mode = inputs.get("extraction_mode", "auto")

    if urls:
        results = await multi_scrape(urls, extraction_mode=mode)
        return {"scrape_results": results, "source": "web_scrape", "urls_scraped": len(results)}
    elif url:
        result = await web_scrape(url, extraction_mode=mode)
        return {"scrape_result": result, "source": "web_scrape"}
    else:
        # Use LLM to determine URLs based on description
        return await _llm_driven_fetch("web_scrape", inputs, description, state)


async def _execute_news_fetch(inputs: dict, description: str) -> dict[str, Any] | None:
    """Execute news fetching from step inputs."""
    query = inputs.get("query", description)
    category = inputs.get("category", "business")
    days_back = inputs.get("days_back", 7)

    if inputs.get("type") == "financial":
        result = await fetch_financial_news(
            symbols=inputs.get("symbols"),
            topics=inputs.get("topics"),
        )
    elif inputs.get("type") == "trends":
        result = await fetch_trends(
            keywords=inputs.get("keywords", [query]),
            geo=inputs.get("geo", "US"),
        )
    else:
        result = await fetch_news(query=query, category=category, days_back=days_back)

    return result


async def _execute_api_call(inputs: dict, description: str, state: BIState) -> dict[str, Any] | None:
    """Execute generic API calls (extensible)."""
    api_type = inputs.get("api_type", "")

    if api_type == "osrm":
        # Drive-time matrix
        origins = inputs.get("origins", [])
        destinations = inputs.get("destinations", [])
        if origins and destinations:
            matrix = await get_drive_time_matrix(origins, destinations)
            return {"drive_time_matrix": matrix, "source": "osrm"}

    # For unrecognized API types, return the inputs as a placeholder
    return {"api_type": api_type, "inputs": inputs, "source": "api_call", "note": "API integration pending"}


async def _llm_driven_fetch(tool: str, inputs: dict, description: str, state: BIState) -> dict[str, Any] | None:
    """Use LLM to determine data fetching strategy for ambiguous requests."""
    llm = get_llm("specialist", temperature=0.0, max_tokens=2048)

    context = f"""Task description: {description}
Tool specified: {tool}
Inputs provided: {json.dumps(inputs)}
User query: {state.get('user_query', '')}

Based on this context, determine what data needs to be fetched and produce tool_calls.
Respond with JSON: {{"tool_calls": [{{"tool": "cube_query|web_scrape|news_fetch", "params": {{...}}}}]}}"""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=context),
    ]

    try:
        response = await llm.ainvoke(messages)
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        parsed = json.loads(content.strip())
        tool_calls = parsed.get("tool_calls", [])

        # Execute the determined tool calls
        all_results: dict[str, Any] = {}
        for call in tool_calls:
            call_tool = call.get("tool")
            call_params = call.get("params", {})

            if call_tool == "cube_query":
                result = await _execute_cube_query(call_params)
            elif call_tool == "web_scrape":
                result = await _execute_web_scrape(call_params, description, state)
            elif call_tool == "news_fetch":
                result = await _execute_news_fetch(call_params, description)
            else:
                result = None

            if result:
                all_results[f"{call_tool}_{len(all_results)}"] = result

        return all_results if all_results else None

    except Exception as e:
        logger.error(f"LLM-driven fetch failed: {e}")
        return None


async def _legacy_fetch(intent: str, state: BIState, ctx: SharedContext) -> dict[str, Any] | None:
    """Legacy intent-based fetching for backward compatibility."""
    if intent == "market_basket":
        result = await cube_query(
            cube="transactions",
            measures=["transactions.basket_count"],
            dimensions=["transactions.order_id", "transactions.product_name"],
            filters={},
            limit=100000,
        )
        if not result or "data" not in result:
            return None
        return _reshape_to_baskets(result["data"], "transactions")

    elif intent == "huff_gravity":
        stores_result = await cube_query(
            cube="stores", measures=[],
            dimensions=["stores.store_id", "stores.name", "stores.lat", "stores.lon",
                        "stores.floor_area_sqft", "stores.attraction_weight", "stores.region"],
            filters={},
        )
        demand_result = await cube_query(
            cube="demand_grid", measures=[],
            dimensions=["demand_grid.geoid", "demand_grid.population",
                        "demand_grid.median_income", "demand_grid.centroid_lat", "demand_grid.centroid_lon"],
            filters={},
        )
        competitors_result = await cube_query(
            cube="competitors", measures=[],
            dimensions=["competitors.osm_id", "competitors.name",
                        "competitors.lat", "competitors.lon", "competitors.brand"],
            filters={},
        )

        stores = stores_result.get("data", []) if stores_result else []
        demand_grid = demand_result.get("data", []) if demand_result else []
        competitors = competitors_result.get("data", []) if competitors_result else []

        if not stores or not demand_grid:
            return None

        store_coords = [(s["stores.lat"], s["stores.lon"]) for s in stores]
        tract_coords = [(t["demand_grid.centroid_lat"], t["demand_grid.centroid_lon"]) for t in demand_grid]
        drive_times = await get_drive_time_matrix(store_coords, tract_coords)

        return {
            "stores": stores,
            "demand_grid": demand_grid,
            "competitors": competitors,
            "drive_time_matrix": drive_times,
            "num_stores": len(stores),
            "num_tracts": len(demand_grid),
            "num_competitors": len(competitors),
        }

    return None


def _reshape_to_baskets(data: list[dict], cube: str) -> dict[str, Any]:
    """Reshape order-product rows into basket format."""
    baskets: dict[str, list[str]] = {}
    order_id_key = f"{cube}.order_id" if f"{cube}.order_id" in (data[0] if data else {}) else "order_id"
    product_key = f"{cube}.product_name" if f"{cube}.product_name" in (data[0] if data else {}) else "product_name"

    for row in data:
        order_id = row.get(order_id_key, row.get("transactions.order_id"))
        product = row.get(product_key, row.get("transactions.product_name"))
        if order_id and product:
            baskets.setdefault(str(order_id), []).append(product)

    transactions = [products for products in baskets.values() if len(products) >= 2]

    return {
        "transactions": transactions,
        "total_baskets": len(transactions),
        "total_products": len(set(p for basket in transactions for p in basket)),
    }


def _count_rows(data: Any) -> int:
    """Count rows in various data formats."""
    if isinstance(data, dict):
        if "data" in data:
            return len(data["data"])
        if "transactions" in data:
            return len(data["transactions"])
        return sum(_count_rows(v) for v in data.values() if isinstance(v, (list, dict)))
    if isinstance(data, list):
        return len(data)
    return 0
