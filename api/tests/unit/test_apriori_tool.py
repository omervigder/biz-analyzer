"""Unit tests for the Apriori/FP-Growth market basket analysis tool."""

import pytest
from src.tools.apriori import run_apriori


class TestRunApriori:
    """Tests for run_apriori tool function."""

    def test_basic_associations(self):
        """Deterministic test: known basket patterns produce expected rules."""
        # Create transactions with obvious associations
        transactions = []
        # Bread + PB always together (100 times)
        for _ in range(100):
            transactions.append(["bread", "peanut_butter"])
        # Milk + cereal together (80 times)
        for _ in range(80):
            transactions.append(["milk", "cereal"])
        # Some noise
        for _ in range(20):
            transactions.append(["bread", "milk", "eggs"])

        result = run_apriori(
            transactions=transactions,
            min_support=0.05,
            min_confidence=0.3,
            min_lift=1.0,
        )

        assert "rules" in result
        assert "stats" in result
        assert len(result["rules"]) > 0

        # bread → peanut_butter should be a top rule
        bread_pb_rules = [
            r for r in result["rules"]
            if "bread" in r["antecedents"] and "peanut_butter" in r["consequents"]
            or "peanut_butter" in r["antecedents"] and "bread" in r["consequents"]
        ]
        assert len(bread_pb_rules) > 0

        # Check rule structure
        first_rule = result["rules"][0]
        assert "antecedents" in first_rule
        assert "consequents" in first_rule
        assert "support" in first_rule
        assert "confidence" in first_rule
        assert "lift" in first_rule
        assert "explanation" in first_rule
        assert first_rule["lift"] >= 1.0

    def test_empty_transactions(self):
        """Empty input returns no rules."""
        result = run_apriori(transactions=[], min_support=0.01, min_confidence=0.3)
        assert result["rules"] == []
        assert result["stats"]["total_baskets"] == 0

    def test_no_frequent_itemsets(self):
        """When min_support is too high, no rules are found."""
        transactions = [
            ["a", "b"],
            ["c", "d"],
            ["e", "f"],
            ["g", "h"],
        ]
        result = run_apriori(
            transactions=transactions,
            min_support=0.9,  # Too high for any pair
            min_confidence=0.3,
        )
        assert result["rules"] == []

    def test_single_item_baskets_excluded(self):
        """Baskets with single items can still produce itemsets if other baskets exist."""
        transactions = [
            ["bread"],  # single item
            ["bread", "butter"],
            ["bread", "butter"],
            ["bread", "butter"],
            ["milk"],   # single item
        ]
        result = run_apriori(
            transactions=transactions,
            min_support=0.3,
            min_confidence=0.3,
        )
        # bread+butter appears in 3/5 = 60% of baskets
        assert result["stats"]["total_baskets"] == 5

    def test_max_rules_limit(self):
        """max_rules parameter limits output."""
        transactions = []
        for _ in range(200):
            transactions.append(["a", "b", "c", "d", "e"])
        for _ in range(150):
            transactions.append(["a", "b", "f", "g"])
        for _ in range(100):
            transactions.append(["c", "d", "h", "i"])

        result = run_apriori(
            transactions=transactions,
            min_support=0.01,
            min_confidence=0.1,
            max_rules=5,
        )
        assert len(result["rules"]) <= 5

    def test_stats_populated(self):
        """Stats dict contains expected keys."""
        transactions = [["a", "b"]] * 50 + [["c", "d"]] * 30
        result = run_apriori(transactions=transactions, min_support=0.1, min_confidence=0.3)

        stats = result["stats"]
        assert "total_baskets" in stats
        assert "unique_products" in stats
        assert stats["total_baskets"] == 80
        assert stats["unique_products"] == 4
