"""Dynamic pricing and price elasticity tool.

Supports:
- Price elasticity estimation
- Optimal price point calculation
- Bundle pricing optimization
- Competitive price positioning
- Markdown timing optimization
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def estimate_price_elasticity(
    price_history: list[dict[str, Any]],
    price_column: str = "price",
    quantity_column: str = "quantity",
    product_column: str | None = None,
) -> dict[str, Any]:
    """Estimate price elasticity of demand using log-log regression.

    E = (% change in quantity) / (% change in price)
    E < -1: elastic (price-sensitive)
    E > -1: inelastic (price-insensitive)

    Args:
        price_history: Historical price-quantity observations
        price_column: Column name for price
        quantity_column: Column name for quantity sold
        product_column: Optional product identifier for multi-product analysis

    Returns:
        dict with elasticity estimates and optimal price ranges
    """
    if not price_history or len(price_history) < 10:
        return {"elasticity": None, "diagnostics": {"error": "Need >= 10 observations"}}

    logger.info(f"Estimating price elasticity: {len(price_history)} observations")

    try:
        df = pd.DataFrame(price_history)
        df[price_column] = pd.to_numeric(df[price_column], errors="coerce")
        df[quantity_column] = pd.to_numeric(df[quantity_column], errors="coerce")
        df = df.dropna(subset=[price_column, quantity_column])

        if product_column and product_column in df.columns:
            # Multi-product: compute elasticity per product
            results = []
            for product, group in df.groupby(product_column):
                if len(group) >= 5:
                    elasticity = _compute_elasticity(
                        group[price_column].values,
                        group[quantity_column].values,
                    )
                    results.append({
                        "product": str(product),
                        **elasticity,
                    })
            results.sort(key=lambda x: x.get("elasticity", 0))
            return {
                "products": results,
                "summary": {
                    "most_elastic": results[0]["product"] if results else None,
                    "least_elastic": results[-1]["product"] if results else None,
                    "avg_elasticity": round(float(np.mean([r["elasticity"] for r in results if r.get("elasticity")])), 3) if results else None,
                },
                "diagnostics": {"method": "log-log OLS", "products_analyzed": len(results)},
                "confidence": 0.78,
            }
        else:
            # Single product
            elasticity = _compute_elasticity(
                df[price_column].values,
                df[quantity_column].values,
            )
            return {
                **elasticity,
                "diagnostics": {"method": "log-log OLS", "observations": len(df)},
                "confidence": 0.78,
            }

    except Exception as e:
        logger.error(f"Price elasticity estimation failed: {e}")
        return {"elasticity": None, "diagnostics": {"error": str(e)}, "confidence": 0.3}


def optimize_bundle_price(
    products: list[dict[str, Any]],
    discount_pct: float = 15.0,
    min_margin_pct: float = 10.0,
) -> dict[str, Any]:
    """Optimize bundle pricing for product combinations.

    Args:
        products: List of products with 'name', 'price', 'cost', 'avg_quantity'
        discount_pct: Bundle discount percentage
        min_margin_pct: Minimum acceptable margin percentage

    Returns:
        dict with optimal bundle configurations
    """
    if not products or len(products) < 2:
        return {"bundles": [], "diagnostics": {"error": "Need >= 2 products"}}

    logger.info(f"Optimizing bundle pricing: {len(products)} products, discount={discount_pct}%")

    try:
        # Generate all 2-product and 3-product combinations
        from itertools import combinations

        bundles = []

        for size in [2, 3]:
            for combo in combinations(range(len(products)), size):
                items = [products[i] for i in combo]
                individual_total = sum(float(p.get("price", 0)) for p in items)
                total_cost = sum(float(p.get("cost", 0)) for p in items)

                bundle_price = individual_total * (1 - discount_pct / 100)
                margin = (bundle_price - total_cost) / bundle_price * 100 if bundle_price > 0 else 0

                if margin >= min_margin_pct:
                    # Estimate demand uplift from bundling (simplified)
                    avg_qty = np.mean([float(p.get("avg_quantity", 1)) for p in items])
                    demand_uplift = 1 + (discount_pct / 100) * 0.8  # Rough elasticity-based estimate

                    bundles.append({
                        "products": [p.get("name", f"Product {i}") for i, p in zip(combo, items)],
                        "individual_total": round(individual_total, 2),
                        "bundle_price": round(bundle_price, 2),
                        "savings_pct": round(discount_pct, 1),
                        "margin_pct": round(margin, 1),
                        "estimated_demand_uplift": round(demand_uplift, 2),
                        "estimated_revenue_impact": round(
                            bundle_price * avg_qty * demand_uplift - individual_total * avg_qty, 2
                        ),
                    })

        # Sort by revenue impact
        bundles.sort(key=lambda x: x["estimated_revenue_impact"], reverse=True)

        return {
            "bundles": bundles[:10],
            "diagnostics": {
                "combinations_evaluated": len(bundles),
                "discount_pct": discount_pct,
                "min_margin_pct": min_margin_pct,
            },
            "confidence": 0.72,
        }

    except Exception as e:
        logger.error(f"Bundle optimization failed: {e}")
        return {"bundles": [], "diagnostics": {"error": str(e)}, "confidence": 0.3}


def optimize_markdown_timing(
    sales_curve: list[dict[str, Any]],
    inventory_remaining: int,
    target_clearance_days: int = 30,
    current_price: float = 100.0,
    cost: float = 40.0,
) -> dict[str, Any]:
    """Determine optimal markdown timing and depth for inventory clearance.

    Args:
        sales_curve: Daily sales data [{date, units_sold, price}]
        inventory_remaining: Current inventory level
        target_clearance_days: Days to clear remaining inventory
        current_price: Current selling price
        cost: Unit cost

    Returns:
        dict with markdown schedule recommendation
    """
    if not sales_curve or len(sales_curve) < 7:
        return {"schedule": [], "diagnostics": {"error": "Need >= 7 days of sales data"}}

    logger.info(f"Optimizing markdown: inventory={inventory_remaining}, target={target_clearance_days} days")

    try:
        df = pd.DataFrame(sales_curve)
        df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce").fillna(0)

        # Current sell-through rate
        avg_daily_sales = float(df["units_sold"].mean())
        if avg_daily_sales <= 0:
            avg_daily_sales = 1.0

        # Days to clear at current rate
        days_to_clear_current = inventory_remaining / avg_daily_sales

        # Calculate required markdown depth
        if days_to_clear_current <= target_clearance_days:
            # No markdown needed
            return {
                "schedule": [],
                "recommendation": "No markdown needed — current sell-through meets target",
                "days_to_clear_at_current_rate": round(days_to_clear_current, 1),
                "diagnostics": {"avg_daily_sales": round(avg_daily_sales, 1)},
                "confidence": 0.85,
            }

        # Simulate markdown scenarios
        scenarios = []
        for markdown_pct in [10, 15, 20, 25, 30, 40, 50]:
            # Assume elasticity of -2.0 (fairly elastic for markdown)
            demand_multiplier = 1 + (markdown_pct / 100) * 2.0
            new_daily_sales = avg_daily_sales * demand_multiplier
            days_to_clear = inventory_remaining / new_daily_sales
            new_price = current_price * (1 - markdown_pct / 100)
            margin_pct = (new_price - cost) / new_price * 100 if new_price > 0 else 0
            total_revenue = new_price * inventory_remaining

            scenarios.append({
                "markdown_pct": markdown_pct,
                "new_price": round(new_price, 2),
                "margin_pct": round(margin_pct, 1),
                "projected_daily_sales": round(new_daily_sales, 1),
                "days_to_clear": round(days_to_clear, 1),
                "total_revenue": round(total_revenue, 2),
                "meets_target": days_to_clear <= target_clearance_days,
            })

        # Find optimal: smallest markdown that meets target while maintaining positive margin
        viable = [s for s in scenarios if s["meets_target"] and s["margin_pct"] > 0]
        optimal = viable[0] if viable else scenarios[-1]

        # Build phased schedule
        schedule = []
        if optimal["markdown_pct"] <= 20:
            schedule = [
                {"day": 1, "markdown_pct": optimal["markdown_pct"], "duration_days": target_clearance_days}
            ]
        else:
            # Two-phase markdown
            phase1_pct = optimal["markdown_pct"] // 2
            phase2_pct = optimal["markdown_pct"]
            schedule = [
                {"day": 1, "markdown_pct": phase1_pct, "duration_days": target_clearance_days // 2},
                {"day": target_clearance_days // 2 + 1, "markdown_pct": phase2_pct, "duration_days": target_clearance_days // 2},
            ]

        return {
            "schedule": schedule,
            "optimal_scenario": optimal,
            "all_scenarios": scenarios,
            "current_metrics": {
                "avg_daily_sales": round(avg_daily_sales, 1),
                "days_to_clear_at_current_rate": round(days_to_clear_current, 1),
                "inventory_remaining": inventory_remaining,
            },
            "diagnostics": {
                "method": "elasticity-based markdown simulation",
                "assumed_elasticity": -2.0,
            },
            "confidence": 0.73,
        }

    except Exception as e:
        logger.error(f"Markdown optimization failed: {e}")
        return {"schedule": [], "diagnostics": {"error": str(e)}, "confidence": 0.3}


def competitive_price_analysis(
    our_products: list[dict[str, Any]],
    competitor_products: list[dict[str, Any]],
    match_on: str = "name",
) -> dict[str, Any]:
    """Compare our prices against competitor prices.

    Args:
        our_products: Our product list with name and price
        competitor_products: Competitor product list with name and price
        match_on: Field to use for matching products

    Returns:
        dict with price comparison and positioning recommendations
    """
    if not our_products or not competitor_products:
        return {"comparisons": [], "diagnostics": {"error": "Need both product lists"}}

    logger.info(f"Competitive analysis: {len(our_products)} vs {len(competitor_products)} products")

    # Simple name-based matching (could be improved with fuzzy matching)
    comparisons = []
    for our_product in our_products:
        our_name = str(our_product.get(match_on, "")).lower()
        our_price = float(our_product.get("price", 0))

        # Find closest competitor match
        best_match = None
        best_score = 0

        for comp in competitor_products:
            comp_name = str(comp.get(match_on, "")).lower()
            # Simple word overlap matching
            our_words = set(our_name.split())
            comp_words = set(comp_name.split())
            overlap = len(our_words & comp_words) / max(len(our_words | comp_words), 1)

            if overlap > best_score:
                best_score = overlap
                best_match = comp

        if best_match and best_score > 0.3:
            comp_price = float(best_match.get("price", 0))
            if comp_price > 0 and our_price > 0:
                price_diff_pct = (our_price - comp_price) / comp_price * 100
                comparisons.append({
                    "our_product": our_product.get(match_on, ""),
                    "our_price": our_price,
                    "competitor_product": best_match.get(match_on, ""),
                    "competitor_price": comp_price,
                    "price_diff_pct": round(price_diff_pct, 1),
                    "position": "premium" if price_diff_pct > 5 else ("discount" if price_diff_pct < -5 else "parity"),
                    "match_confidence": round(best_score, 2),
                })

    # Summary
    if comparisons:
        avg_diff = np.mean([c["price_diff_pct"] for c in comparisons])
        premium_count = sum(1 for c in comparisons if c["position"] == "premium")
        discount_count = sum(1 for c in comparisons if c["position"] == "discount")
    else:
        avg_diff = 0
        premium_count = discount_count = 0

    return {
        "comparisons": comparisons,
        "summary": {
            "avg_price_difference_pct": round(float(avg_diff), 1),
            "premium_products": premium_count,
            "discount_products": discount_count,
            "parity_products": len(comparisons) - premium_count - discount_count,
            "overall_position": "premium" if avg_diff > 5 else ("discount" if avg_diff < -5 else "parity"),
        },
        "diagnostics": {
            "matched_products": len(comparisons),
            "our_total": len(our_products),
            "competitor_total": len(competitor_products),
        },
        "confidence": 0.70,
    }


def _compute_elasticity(prices: np.ndarray, quantities: np.ndarray) -> dict[str, Any]:
    """Compute price elasticity using log-log regression."""
    # Filter out zeros/negatives for log transform
    mask = (prices > 0) & (quantities > 0)
    prices = prices[mask]
    quantities = quantities[mask]

    if len(prices) < 5:
        return {"elasticity": None, "r_squared": 0, "error": "Insufficient valid observations"}

    log_p = np.log(prices)
    log_q = np.log(quantities)

    # Simple OLS: log(Q) = a + E * log(P)
    A = np.vstack([log_p, np.ones(len(log_p))]).T
    result = np.linalg.lstsq(A, log_q, rcond=None)
    elasticity = float(result[0][0])

    # R-squared
    predicted = A @ result[0]
    ss_res = float(np.sum((log_q - predicted) ** 2))
    ss_tot = float(np.sum((log_q - np.mean(log_q)) ** 2))
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    # Optimal price (where marginal revenue = 0)
    # For linear demand: optimal markup = 1 / (1 + 1/E)
    if elasticity < -1:
        optimal_markup = 1 / (1 + 1 / elasticity)
        avg_cost = float(np.mean(prices)) * 0.5  # Rough cost estimate (50% margin assumption)
        optimal_price = avg_cost / (1 - optimal_markup) if optimal_markup < 1 else None
    else:
        optimal_price = None

    return {
        "elasticity": round(elasticity, 3),
        "r_squared": round(r_squared, 3),
        "interpretation": (
            "Elastic (price-sensitive)" if elasticity < -1
            else "Inelastic (price-insensitive)" if elasticity > -1 and elasticity < 0
            else "Positive (luxury/Veblen good)"
        ),
        "optimal_price": round(optimal_price, 2) if optimal_price else None,
        "current_avg_price": round(float(np.mean(prices)), 2),
        "price_range": {"min": round(float(prices.min()), 2), "max": round(float(prices.max()), 2)},
    }
