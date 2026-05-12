"""Apriori / FP-Growth market basket analysis tool."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

logger = logging.getLogger(__name__)


def run_apriori(
    transactions: list[list[str]],
    min_support: float = 0.01,
    min_confidence: float = 0.3,
    min_lift: float = 1.0,
    max_rules: int = 20,
) -> dict[str, Any]:
    """Run Apriori/FP-Growth market basket analysis on transaction data.

    Args:
        transactions: List of baskets, each basket is a list of product names
        min_support: Minimum support threshold (fraction of baskets containing itemset)
        min_confidence: Minimum confidence threshold (P(consequent|antecedent))
        min_lift: Minimum lift threshold (confidence / expected confidence)
        max_rules: Maximum number of rules to return

    Returns:
        dict with:
            - rules: top association rules sorted by lift
            - stats: summary statistics
    """
    if not transactions:
        return {"rules": [], "stats": {"total_baskets": 0, "itemsets_found": 0}}

    logger.info(
        f"Running Apriori: {len(transactions)} baskets, "
        f"min_support={min_support}, min_confidence={min_confidence}"
    )

    # Encode transactions into one-hot format
    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_array, columns=te.columns_)

    # Run FP-Growth (faster than Apriori for larger datasets)
    try:
        frequent_itemsets = apriori(
            df,
            min_support=min_support,
            use_colnames=True,
            max_len=3,  # Limit to 2-3 item rules for interpretability
        )
    except Exception as e:
        logger.error(f"Apriori failed: {e}")
        return {"rules": [], "stats": {"error": str(e)}}

    if frequent_itemsets.empty:
        logger.info("No frequent itemsets found with given thresholds")
        return {"rules": [], "stats": {"total_baskets": len(transactions), "itemsets_found": 0}}

    # Generate association rules
    try:
        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence,
        )
    except Exception as e:
        logger.error(f"Association rules generation failed: {e}")
        return {"rules": [], "stats": {"error": str(e)}}

    if rules.empty:
        return {"rules": [], "stats": {"total_baskets": len(transactions), "itemsets_found": len(frequent_itemsets)}}

    # Filter by lift
    rules = rules[rules["lift"] >= min_lift]

    # Sort by lift and take top N
    top_rules = rules.nlargest(max_rules, "lift")

    # Format output
    formatted_rules = []
    for _, row in top_rules.iterrows():
        antecedents = sorted(list(row["antecedents"]))
        consequents = sorted(list(row["consequents"]))

        formatted_rules.append({
            "antecedents": antecedents,
            "consequents": consequents,
            "support": round(float(row["support"]), 4),
            "confidence": round(float(row["confidence"]), 4),
            "lift": round(float(row["lift"]), 2),
            "conviction": round(float(row["conviction"]), 2) if row["conviction"] != float("inf") else 999.99,
            "explanation": (
                f"When customers buy {', '.join(antecedents)}, "
                f"they also buy {', '.join(consequents)} with "
                f"{round(float(row['confidence']) * 100, 1)}% confidence "
                f"(lift={round(float(row['lift']), 2)}x above random chance)."
            ),
        })

    stats = {
        "total_baskets": len(transactions),
        "unique_products": len(te.columns_),
        "itemsets_found": len(frequent_itemsets),
        "rules_found": len(rules),
        "rules_returned": len(formatted_rules),
    }

    logger.info(f"Apriori complete: {len(formatted_rules)} rules returned")
    return {"rules": formatted_rules, "stats": stats}
