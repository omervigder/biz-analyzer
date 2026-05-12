"""Data Scientist node — multi-model analytical engine.

Supports:
- Market basket analysis (FP-Growth)
- Huff Gravity model (site selection)
- Time-series forecasting and anomaly detection
- Clustering and segmentation (K-Means, DBSCAN, RFM)
- NLP and sentiment analysis
- Price elasticity and optimization
- Custom Python execution (sandbox)
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ...settings import settings
from ...llm import get_llm
from ...shared_context import SharedContext
from ...tools.apriori import run_apriori
from ...tools.huff import run_huff
from ...tools.time_series import forecast_demand, detect_anomalies, decompose_series
from ...tools.clustering import run_kmeans, run_dbscan, run_rfm_segmentation
from ...tools.nlp import analyze_sentiment, extract_topics, extract_keywords, compare_texts
from ...tools.pricing import (
    estimate_price_elasticity, optimize_bundle_price,
    optimize_markdown_timing, competitive_price_analysis,
)
from ...tools.python_sandbox import execute_python
from ..state import BIState, StreamEvent, ErrorEvent, StepResult, AnalysisResult

logger = logging.getLogger(__name__)

# Tool registry maps tool names to their execution functions
TOOL_REGISTRY = {
    "market_basket": "_run_market_basket",
    "huff_gravity": "_run_huff_gravity",
    "time_series": "_run_time_series",
    "clustering": "_run_clustering",
    "nlp_analysis": "_run_nlp",
    "price_elasticity": "_run_pricing",
    "python_sandbox": "_run_sandbox",
}

SYSTEM_PROMPT = """You are the Data Scientist agent in a multi-agent BI platform.

Your role is to run analytical models and statistical computations on prepared data.
You do NOT fetch data — that's the Data Engineer's job.
You do NOT make business decisions — that's the Product Analyst's job.

Given the task description, available data, and specified tool, determine the exact
model parameters to use.

## YOUR CAPABILITIES:
- market_basket: FP-Growth association rules (params: min_support, min_confidence, min_lift)
- huff_gravity: Huff gravity model (params: alpha, beta)
- time_series: Forecasting, anomaly detection, decomposition (params: periods, frequency, sensitivity)
- clustering: K-Means, DBSCAN, RFM segmentation (params: n_clusters, features, eps, min_samples)
- nlp_analysis: Sentiment, topic modeling, keywords (params: n_topics, granularity)
- price_elasticity: Elasticity estimation, bundle/markdown optimization
- python_sandbox: Custom Python code for specialized analyses

## RESPONSE FORMAT (JSON only):
{
  "model": "model_name",
  "params": {...},
  "reasoning": "Why these parameters were chosen"
}"""


async def data_scientist_node(state: BIState) -> dict:
    """Run the appropriate analytical model based on the current step."""
    session_id = state.get("session_id", "unknown")
    current_step_id = state.get("current_step_id", "")
    execution_plan = state.get("execution_plan")
    intent = state.get("intent", "unknown")
    raw_data = state.get("raw_data")

    logger.info(f"[{session_id}] Data Scientist processing step: {current_step_id}")

    events: list[StreamEvent] = [
        {"node": "data_scientist", "status": "start",
         "message": f"Running analysis (step: {current_step_id})...", "data": None}
    ]

    # If raw_data is insufficient for multi-source models, load from shared context
    sr_list = state.get("step_results", [])
    if not raw_data:
        raw_data = _load_from_artifacts(session_id, sr_list)

    if not raw_data:
        events.append(
            {"node": "data_scientist", "status": "error",
             "message": "No data received from upstream", "data": None}
        )
        return {
            "analysis": None,
            "errors": [ErrorEvent(
                node="data_scientist",
                error_type="no_data",
                message="Data Scientist received no raw_data from upstream",
                recoverable=False,
            )],
            "stream_events": events,
        }

    # Find current step
    current_step = None
    if execution_plan and execution_plan.get("steps"):
        for step in execution_plan["steps"]:
            if step["step_id"] == current_step_id:
                current_step = step
                break

    try:
        ctx = SharedContext(session_id)

        # For multi-source models (huff_gravity), always merge all DE artifacts
        tool_name = current_step.get("tool", "") if current_step else ""
        if tool_name == "huff_gravity" or intent == "huff_gravity":
            merged = _load_from_artifacts(session_id, sr_list)
            if merged:
                raw_data = {**(raw_data or {}), **merged}

        if current_step:
            analysis = await _execute_model_step(current_step, raw_data, state, ctx)
        else:
            # Legacy fallback
            analysis = await _legacy_analysis(intent, raw_data)

        if analysis is None:
            events.append(
                {"node": "data_scientist", "status": "error",
                 "message": "Analysis returned no results", "data": None}
            )
            return {
                "analysis": None,
                "errors": [ErrorEvent(
                    node="data_scientist",
                    error_type="analysis_failed",
                    message="Analytical model returned no results",
                    recoverable=False,
                )],
                "stream_events": events,
            }

        # Save analysis to shared context
        artifact_id = ctx.save_json(
            analysis,
            created_by="data_scientist",
            description=f"Analysis: {analysis.get('analysis_type', 'unknown')}",
            tags=[intent, current_step_id, analysis.get("analysis_type", "")],
        )

        # Update confidence (rolling minimum)
        confidence = min(state.get("confidence", 1.0), analysis["confidence"])
        warning_msg = " (LOW CONFIDENCE)" if confidence < 0.85 else ""

        # Build step result
        step_result = StepResult(
            step_id=current_step_id,
            agent="data_scientist",
            status="success",
            artifact_ids=[artifact_id],
            summary=f"{analysis['analysis_type']}: {analysis['model_used']}{warning_msg}",
            confidence=analysis["confidence"],
            metadata={
                "model_used": analysis["model_used"],
                "result_count": len(analysis["results"]),
                "parameters": analysis["parameters"],
            },
        )

        events.append(
            {"node": "data_scientist", "status": "complete",
             "message": f"Analysis complete{warning_msg}. Model: {analysis['model_used']}",
             "data": {"analysis_type": analysis["analysis_type"],
                      "result_count": len(analysis["results"]),
                      "confidence": confidence,
                      "artifact_id": artifact_id}}
        )

        return {
            "analysis": analysis,
            "confidence": confidence,
            "step_results": [step_result],
            "artifact_summary": ctx.get_summary(),
            "stream_events": events,
        }

    except Exception as e:
        logger.error(f"[{session_id}] Data Scientist error: {e}")
        events.append(
            {"node": "data_scientist", "status": "error", "message": str(e), "data": None}
        )
        return {
            "analysis": None,
            "errors": [ErrorEvent(
                node="data_scientist",
                error_type="model_error",
                message=f"Model execution failed: {e}",
                recoverable=False,
            )],
            "stream_events": events,
        }


async def _execute_model_step(
    step: dict, raw_data: dict, state: BIState, ctx: SharedContext
) -> AnalysisResult | None:
    """Execute a specific model based on the plan step."""
    tool = step.get("tool", "")
    inputs = step.get("inputs", {})

    if tool == "market_basket":
        return await _run_market_basket(raw_data, inputs)
    elif tool == "huff_gravity":
        return await _run_huff_gravity(raw_data, inputs)
    elif tool == "time_series":
        return await _run_time_series(raw_data, inputs)
    elif tool == "clustering":
        return await _run_clustering(raw_data, inputs)
    elif tool == "nlp_analysis":
        return await _run_nlp(raw_data, inputs)
    elif tool == "price_elasticity":
        return await _run_pricing(raw_data, inputs)
    elif tool == "python_sandbox":
        return await _run_sandbox(raw_data, inputs, state)
    else:
        # Use LLM to determine model selection
        return await _llm_driven_analysis(tool, raw_data, inputs, state)


async def _run_market_basket(raw_data: dict, inputs: dict) -> AnalysisResult | None:
    """Run FP-Growth market basket analysis."""
    transactions = raw_data.get("transactions", [])
    if not transactions:
        return None

    min_support = inputs.get("min_support", 0.01)
    min_confidence = inputs.get("min_confidence", 0.3)
    min_lift = inputs.get("min_lift", 1.0)

    result = run_apriori(
        transactions=transactions,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
    )

    if not result["rules"]:
        return None

    max_confidence = max(r["confidence"] for r in result["rules"])

    return AnalysisResult(
        analysis_type="market_basket",
        results=result["rules"],
        confidence=min(0.95, max_confidence + 0.3),
        model_used="FP-Growth (mlxtend)",
        parameters={
            "min_support": min_support,
            "min_confidence": min_confidence,
            "min_lift": min_lift,
            "total_baskets": raw_data.get("total_baskets", 0),
        },
        explanation=(
            f"Ran FP-Growth algorithm on {raw_data.get('total_baskets', 0)} baskets. "
            f"Found {len(result['rules'])} association rules meeting thresholds."
        ),
    )


async def _run_huff_gravity(raw_data: dict, inputs: dict) -> AnalysisResult | None:
    """Run Huff Gravity model for site selection."""
    stores = raw_data.get("stores", [])
    demand_grid = raw_data.get("demand_grid", [])
    competitors = raw_data.get("competitors", [])
    drive_time_matrix = raw_data.get("drive_time_matrix")

    if not stores or not demand_grid:
        return None

    alpha = inputs.get("alpha", 1.0)
    beta = inputs.get("beta", 2.0)

    result = run_huff(
        stores=stores,
        demand_grid=demand_grid,
        competitors=competitors,
        drive_time_matrix=drive_time_matrix,
        alpha=alpha,
        beta=beta,
    )

    if not result["candidates"]:
        return None

    return AnalysisResult(
        analysis_type="huff_gravity",
        results=result["candidates"],
        confidence=result.get("model_confidence", 0.88),
        model_used="Huff Gravity Model",
        parameters={"alpha": alpha, "beta": beta, "num_stores": len(stores),
                    "num_tracts": len(demand_grid), "num_competitors": len(competitors)},
        explanation=(
            f"Computed Huff gravity probabilities for {len(demand_grid)} census tracts "
            f"across {len(stores)} existing stores and {len(competitors)} competitors. "
            f"P_ij = (S_j^α / D_ij^β) / Σ_k(S_k^α / D_ik^β) with α={alpha}, β={beta}."
        ),
    )


async def _run_time_series(raw_data: dict, inputs: dict) -> AnalysisResult | None:
    """Run time-series analysis (forecast, anomaly detection, or decomposition)."""
    sub_tool = inputs.get("sub_tool", "forecast")
    time_series_data = raw_data.get("data", raw_data.get("time_series", []))

    if not time_series_data:
        return None

    date_col = inputs.get("date_column", "date")
    value_col = inputs.get("value_column", "value")

    if sub_tool == "forecast":
        result = forecast_demand(
            time_series=time_series_data,
            date_column=date_col,
            value_column=value_col,
            periods=inputs.get("periods", 90),
            frequency=inputs.get("frequency", "D"),
            include_seasonality=inputs.get("include_seasonality", True),
        )
        analysis_type = "demand_forecast"
        model_used = "Holt-Winters Exponential Smoothing"

    elif sub_tool == "anomaly_detection":
        result = detect_anomalies(
            time_series=time_series_data,
            date_column=date_col,
            value_column=value_col,
            sensitivity=inputs.get("sensitivity", 2.0),
        )
        analysis_type = "anomaly_detection"
        model_used = "Rolling Z-Score Anomaly Detection"

    elif sub_tool == "decomposition":
        result = decompose_series(
            time_series=time_series_data,
            date_column=date_col,
            value_column=value_col,
            frequency=inputs.get("frequency", "D"),
        )
        analysis_type = "time_series_decomposition"
        model_used = "Seasonal Decomposition (additive)"

    else:
        return None

    confidence = result.get("confidence", 0.7)
    results_data = result.get("forecast", result.get("anomalies", result.get("components", [])))
    if isinstance(results_data, dict):
        results_data = [results_data]

    return AnalysisResult(
        analysis_type=analysis_type,
        results=results_data if isinstance(results_data, list) else [results_data],
        confidence=confidence,
        model_used=model_used,
        parameters=inputs,
        explanation=json.dumps(result.get("diagnostics", {})),
    )


async def _run_clustering(raw_data: dict, inputs: dict) -> AnalysisResult | None:
    """Run clustering/segmentation analysis."""
    sub_tool = inputs.get("sub_tool", "kmeans")
    data = raw_data.get("data", [])

    if not data:
        return None

    if sub_tool == "kmeans":
        features = inputs.get("features", [])
        if not features and data:
            # Auto-detect numeric features
            features = [k for k, v in data[0].items() if isinstance(v, (int, float))]

        result = run_kmeans(
            data=data,
            features=features,
            n_clusters=inputs.get("n_clusters"),
            label_column=inputs.get("label_column"),
        )
        model_used = "K-Means Clustering"

    elif sub_tool == "dbscan":
        features = inputs.get("features", [])
        result = run_dbscan(
            data=data,
            features=features,
            eps=inputs.get("eps", 0.5),
            min_samples=inputs.get("min_samples", 5),
            label_column=inputs.get("label_column"),
        )
        model_used = "DBSCAN Density Clustering"

    elif sub_tool == "rfm":
        result = run_rfm_segmentation(
            transactions=data,
            customer_column=inputs.get("customer_column", "customer_id"),
            date_column=inputs.get("date_column", "date"),
            amount_column=inputs.get("amount_column", "amount"),
            n_segments=inputs.get("n_segments", 5),
        )
        model_used = "RFM Segmentation"

    else:
        return None

    confidence = result.get("confidence", 0.7)
    results_data = result.get("clusters", result.get("segments", []))

    return AnalysisResult(
        analysis_type="clustering",
        results=results_data,
        confidence=confidence,
        model_used=model_used,
        parameters=inputs,
        explanation=json.dumps(result.get("diagnostics", {})),
    )


async def _run_nlp(raw_data: dict, inputs: dict) -> AnalysisResult | None:
    """Run NLP analysis (sentiment, topics, keywords)."""
    sub_tool = inputs.get("sub_tool", "sentiment")
    texts = raw_data.get("texts", [])

    # Try to extract texts from various data shapes
    if not texts:
        data_list = raw_data.get("data", [])
        if data_list and isinstance(data_list, list):
            # Check if items have a text/review field
            for field in ("text", "review", "comment", "feedback", "description"):
                extracted = [item.get(field, "") for item in data_list if isinstance(item, dict) and item.get(field)]
                if extracted:
                    texts = extracted
                    break

    if not texts:
        # Try to extract text from scrape results
        scrape_results = raw_data.get("scrape_results", [])
        if scrape_results:
            texts = []
            for sr in scrape_results:
                for item in sr.get("items", []):
                    if item.get("text"):
                        texts.append(item["text"])

    if not texts:
        return None

    if sub_tool == "sentiment":
        result = analyze_sentiment(
            texts=texts,
            text_field=inputs.get("text_field", "text"),
            granularity=inputs.get("granularity", "document"),
        )
        model_used = "Sentiment Analysis (TextBlob)"
        results_data = result.get("sentiments", [])
        if result.get("aggregate"):
            results_data = [result["aggregate"]] + results_data[:10]

    elif sub_tool == "topics":
        result = extract_topics(
            texts=texts,
            text_field=inputs.get("text_field", "text"),
            n_topics=inputs.get("n_topics", 5),
        )
        model_used = "Topic Modeling (NMF)"
        results_data = result.get("topics", [])

    elif sub_tool == "keywords":
        # Join all texts for keyword extraction
        all_text = " ".join(t if isinstance(t, str) else str(t.get("text", "")) for t in texts)
        result = extract_keywords(
            text=all_text,
            n_keywords=inputs.get("n_keywords", 20),
        )
        model_used = "Keyword Extraction (TF-IDF)"
        results_data = result.get("keywords", [])

    elif sub_tool == "compare":
        text_a = inputs.get("text_a", "")
        text_b = inputs.get("text_b", "")
        result = compare_texts(text_a, text_b)
        model_used = "Text Comparison"
        results_data = [result]

    else:
        return None

    confidence = result.get("confidence", 0.7)

    return AnalysisResult(
        analysis_type="nlp_analysis",
        results=results_data,
        confidence=confidence,
        model_used=model_used,
        parameters=inputs,
        explanation=json.dumps(result.get("diagnostics", {})),
    )


async def _run_pricing(raw_data: dict, inputs: dict) -> AnalysisResult | None:
    """Run pricing analysis."""
    sub_tool = inputs.get("sub_tool", "elasticity")
    data = raw_data.get("data", raw_data.get("price_history", []))

    if sub_tool == "elasticity":
        result = estimate_price_elasticity(
            price_history=data,
            price_column=inputs.get("price_column", "price"),
            quantity_column=inputs.get("quantity_column", "quantity"),
            product_column=inputs.get("product_column"),
        )
        model_used = "Price Elasticity (Log-Log OLS)"
        results_data = result.get("products", [result]) if "products" in result else [result]

    elif sub_tool == "bundle":
        products = raw_data.get("products", data)
        result = optimize_bundle_price(
            products=products,
            discount_pct=inputs.get("discount_pct", 15.0),
            min_margin_pct=inputs.get("min_margin_pct", 10.0),
        )
        model_used = "Bundle Price Optimization"
        results_data = result.get("bundles", [])

    elif sub_tool == "markdown":
        result = optimize_markdown_timing(
            sales_curve=data,
            inventory_remaining=inputs.get("inventory_remaining", 100),
            target_clearance_days=inputs.get("target_clearance_days", 30),
            current_price=inputs.get("current_price", 100.0),
            cost=inputs.get("cost", 40.0),
        )
        model_used = "Markdown Timing Optimization"
        results_data = result.get("all_scenarios", [])

    elif sub_tool == "competitive":
        our_products = raw_data.get("our_products", [])
        competitor_products = raw_data.get("competitor_products", [])
        result = competitive_price_analysis(our_products, competitor_products)
        model_used = "Competitive Price Analysis"
        results_data = result.get("comparisons", [])

    else:
        return None

    confidence = result.get("confidence", 0.7)

    return AnalysisResult(
        analysis_type="pricing",
        results=results_data,
        confidence=confidence,
        model_used=model_used,
        parameters=inputs,
        explanation=json.dumps(result.get("diagnostics", result.get("summary", {}))),
    )


async def _run_sandbox(raw_data: dict, inputs: dict, state: BIState) -> AnalysisResult | None:
    """Run custom Python code in sandbox."""
    code = inputs.get("code", "")
    if not code:
        # Use LLM to generate code based on the task description
        code = await _generate_analysis_code(inputs, raw_data, state)
        if not code:
            return None

    result = execute_python(code=code, input_data=raw_data)

    if result.get("error") and not result.get("result"):
        return AnalysisResult(
            analysis_type="custom_analysis",
            results=[{"error": result["error"]}],
            confidence=0.3,
            model_used="Python Sandbox",
            parameters={"code_length": len(code)},
            explanation=f"Execution error: {result['error'][:200]}",
        )

    sandbox_result = result.get("result", result.get("output", ""))
    if isinstance(sandbox_result, list):
        results_data = sandbox_result
    elif isinstance(sandbox_result, dict):
        results_data = [sandbox_result]
    else:
        results_data = [{"output": str(sandbox_result)[:5000]}]

    return AnalysisResult(
        analysis_type="custom_analysis",
        results=results_data,
        confidence=0.75,
        model_used="Python Sandbox",
        parameters={"code_length": len(code), "execution_time_ms": result.get("execution_time_ms", 0)},
        explanation=f"Custom Python analysis executed in {result.get('execution_time_ms', 0)}ms",
    )


async def _generate_analysis_code(inputs: dict, raw_data: dict, state: BIState) -> str | None:
    """Use LLM to generate analysis code for the sandbox."""
    llm = get_llm("specialist", temperature=0.0, max_tokens=2048)

    data_keys = list(raw_data.keys()) if isinstance(raw_data, dict) else ["list_data"]
    sample = json.dumps(
        {k: v[:3] if isinstance(v, list) else v for k, v in raw_data.items()} if isinstance(raw_data, dict) else raw_data[:3],
        default=str,
    )[:2000]

    prompt = f"""Generate Python analysis code for the following task.

Task: {inputs.get('description', state.get('user_query', ''))}
Available data keys: {data_keys}
Data sample: {sample}

The code must:
1. Use the `data` variable (dict with the keys above)
2. Set `result` to a list of dicts or a dict with the findings
3. Use only: numpy, pandas, scipy.stats, sklearn modules, math, statistics
4. Be concise and focused on the analysis task

Respond with ONLY the Python code, no markdown."""

    try:
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        code = response.content.strip()
        if code.startswith("```"):
            code = code.split("\n", 1)[1].rsplit("```", 1)[0]
        return code
    except Exception as e:
        logger.error(f"Code generation failed: {e}")
        return None


async def _llm_driven_analysis(tool: str, raw_data: dict, inputs: dict, state: BIState) -> AnalysisResult | None:
    """Fallback: use LLM to determine model selection."""
    # Map common tool names to our known tools
    tool_mapping = {
        "forecast": ("time_series", {"sub_tool": "forecast"}),
        "anomaly": ("time_series", {"sub_tool": "anomaly_detection"}),
        "segment": ("clustering", {"sub_tool": "kmeans"}),
        "sentiment": ("nlp_analysis", {"sub_tool": "sentiment"}),
        "topics": ("nlp_analysis", {"sub_tool": "topics"}),
        "elasticity": ("price_elasticity", {"sub_tool": "elasticity"}),
    }

    for keyword, (mapped_tool, extra_inputs) in tool_mapping.items():
        if keyword in tool.lower():
            merged_inputs = {**inputs, **extra_inputs}
            step = {"tool": mapped_tool, "inputs": merged_inputs}
            return await _execute_model_step(step, raw_data, state, SharedContext(state.get("session_id", "")))

    # Ultimate fallback: sandbox
    return await _run_sandbox(raw_data, inputs, state)


async def _legacy_analysis(intent: str, raw_data: dict) -> AnalysisResult | None:
    """Legacy intent-based analysis for backward compatibility."""
    if intent == "market_basket":
        return await _run_market_basket(raw_data, {})
    elif intent == "huff_gravity":
        return await _run_huff_gravity(raw_data, {})
    return None


def _load_from_artifacts(session_id: str, step_results: list) -> dict[str, Any] | None:
    """Load and merge all Data Engineer artifacts into a single raw_data dict.

    This handles multi-step data fetching (e.g., Huff needs stores + demand_grid + competitors).
    """
    if not session_id:
        return None

    try:
        ctx = SharedContext(session_id)
        de_artifacts = ctx.list_artifacts(created_by="data_engineer")

        if not de_artifacts:
            return None

        merged: dict[str, Any] = {}
        for artifact in de_artifacts:
            try:
                data = ctx.load_json(artifact.artifact_id)
                if isinstance(data, dict):
                    # Merge intelligently based on content
                    if "stores" in data:
                        merged["stores"] = data["stores"]
                    elif "data" in data and data.get("cube") == "stores":
                        merged["stores"] = data["data"]
                    elif "data" in data and data.get("cube") == "competitors":
                        merged["competitors"] = data["data"]
                    elif "data" in data and data.get("cube") == "demand_grid":
                        merged["demand_grid"] = data["data"]
                    elif "transactions" in data:
                        merged.update(data)
                    elif "data" in data:
                        # Try to identify by content
                        sample = data["data"][:1] if data["data"] else []
                        if sample:
                            keys_str = str(list(sample[0].keys())).lower()
                            if "store" in keys_str or "floor_area" in keys_str:
                                merged["stores"] = data["data"]
                            elif "competitor" in keys_str or "brand" in keys_str:
                                merged["competitors"] = data["data"]
                            elif "population" in keys_str or "geoid" in keys_str or "median_income" in keys_str:
                                merged["demand_grid"] = data["data"]
                            else:
                                merged.setdefault("data", []).extend(data["data"])
                    else:
                        merged.update(data)
            except Exception:
                continue

        return merged if merged else None

    except Exception:
        return None
