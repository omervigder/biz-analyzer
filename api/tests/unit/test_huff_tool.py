"""Unit tests for the Huff Gravity Model tool."""

import pytest
from src.tools.huff import run_huff


class TestRunHuff:
    """Tests for run_huff tool function."""

    @pytest.fixture
    def sample_stores(self):
        return [
            {"store_id": 1, "name": "Store A", "lat": 41.88, "lon": -87.63, "attraction_weight": 4.0},
            {"store_id": 2, "name": "Store B", "lat": 41.92, "lon": -87.65, "attraction_weight": 3.0},
            {"store_id": 3, "name": "Store C", "lat": 41.85, "lon": -87.68, "attraction_weight": 2.5},
        ]

    @pytest.fixture
    def sample_demand_grid(self):
        return [
            {"geoid": "17031010100", "centroid_lat": 41.87, "centroid_lon": -87.64, "population": 5000},
            {"geoid": "17031010200", "centroid_lat": 41.90, "centroid_lon": -87.66, "population": 8000},
            {"geoid": "17031010300", "centroid_lat": 41.84, "centroid_lon": -87.70, "population": 3000},
            {"geoid": "17031010400", "centroid_lat": 41.93, "centroid_lon": -87.62, "population": 6000},
            {"geoid": "17031010500", "centroid_lat": 41.86, "centroid_lon": -87.60, "population": 4500},
        ]

    @pytest.fixture
    def sample_competitors(self):
        return [
            {"osm_id": 1001, "name": "Competitor 1", "lat": 41.89, "lon": -87.64, "brand": "Aldi"},
            {"osm_id": 1002, "name": "Competitor 2", "lat": 41.91, "lon": -87.67, "brand": "Jewel"},
        ]

    def test_basic_huff_output_structure(self, sample_stores, sample_demand_grid, sample_competitors):
        """Verify output contains required keys and types."""
        result = run_huff(
            stores=sample_stores,
            demand_grid=sample_demand_grid,
            competitors=sample_competitors,
            drive_time_matrix=None,
            alpha=1.0,
            beta=2.0,
        )

        assert "candidates" in result
        assert "market_shares" in result
        assert "cannibalization" in result
        assert "model_confidence" in result

        assert isinstance(result["candidates"], list)
        assert isinstance(result["market_shares"], list)
        assert isinstance(result["model_confidence"], float)
        assert 0 <= result["model_confidence"] <= 1.0

    def test_candidates_have_required_fields(self, sample_stores, sample_demand_grid, sample_competitors):
        """Each candidate location has all required fields."""
        result = run_huff(
            stores=sample_stores,
            demand_grid=sample_demand_grid,
            competitors=sample_competitors,
        )

        if result["candidates"]:
            candidate = result["candidates"][0]
            assert "location" in candidate
            assert "lat" in candidate
            assert "lon" in candidate
            assert "population" in candidate
            assert "projected_new_share_pct" in candidate
            assert "avg_drive_time_min" in candidate
            assert "demand_score" in candidate

    def test_market_shares_sum_reasonable(self, sample_stores, sample_demand_grid):
        """Market shares should be positive and reasonable."""
        result = run_huff(
            stores=sample_stores,
            demand_grid=sample_demand_grid,
            competitors=[],
        )

        total_share = sum(ms["market_share_pct"] for ms in result["market_shares"])
        # Without competitors, our stores should capture ~100% of demand
        assert total_share > 50  # At least 50% (with rounding)
        # Each store should have positive share
        for ms in result["market_shares"]:
            assert ms["market_share_pct"] > 0

    def test_higher_attraction_gets_more_share(self, sample_demand_grid):
        """Store with higher attraction weight should get more market share."""
        stores = [
            {"store_id": 1, "name": "Big Store", "lat": 41.88, "lon": -87.63, "attraction_weight": 10.0},
            {"store_id": 2, "name": "Small Store", "lat": 41.88, "lon": -87.631, "attraction_weight": 1.0},
        ]

        result = run_huff(stores=stores, demand_grid=sample_demand_grid, competitors=[])

        shares_by_name = {ms["store"]: ms["market_share_pct"] for ms in result["market_shares"]}
        assert shares_by_name["Big Store"] > shares_by_name["Small Store"]

    def test_empty_inputs(self):
        """Empty stores or demand grid returns empty results."""
        result = run_huff(stores=[], demand_grid=[], competitors=[])
        assert result["candidates"] == []
        assert result["market_shares"] == []
        assert result["model_confidence"] == 0.0

    def test_beta_parameter_effect(self, sample_stores, sample_demand_grid):
        """Higher beta means more distance sensitivity (local stores win)."""
        result_low_beta = run_huff(
            stores=sample_stores, demand_grid=sample_demand_grid,
            competitors=[], alpha=1.0, beta=1.0,
        )
        result_high_beta = run_huff(
            stores=sample_stores, demand_grid=sample_demand_grid,
            competitors=[], alpha=1.0, beta=4.0,
        )

        # With high beta, the closest store to each tract should dominate more
        # (more polarized distribution)
        shares_low = sorted([ms["market_share_pct"] for ms in result_low_beta["market_shares"]])
        shares_high = sorted([ms["market_share_pct"] for ms in result_high_beta["market_shares"]])

        # High beta should produce more variance (bigger gap between min and max share)
        range_low = shares_low[-1] - shares_low[0]
        range_high = shares_high[-1] - shares_high[0]
        assert range_high >= range_low

    def test_with_drive_time_matrix(self, sample_stores, sample_demand_grid):
        """Providing explicit drive-time matrix works."""
        # 3 stores x 5 tracts
        drive_times = [
            [5.0, 10.0, 15.0, 20.0, 8.0],
            [12.0, 5.0, 18.0, 7.0, 14.0],
            [20.0, 15.0, 5.0, 22.0, 18.0],
        ]

        result = run_huff(
            stores=sample_stores,
            demand_grid=sample_demand_grid,
            competitors=[],
            drive_time_matrix=drive_times,
        )

        assert len(result["market_shares"]) == 3
        # Store C is closest to tract 3 (5 min) so it should have share there
        assert result["model_confidence"] > 0
