"""Unit tests for orchestrator routing logic."""

import pytest
from src.graph.builder import (
    _route_after_orchestrator,
    _route_after_data_engineer,
    _route_after_data_scientist,
)
from src.graph.state import BIState, ErrorEvent


class TestOrchestratorRouting:
    """Test routing decisions from orchestrator node."""

    def _make_state(self, **kwargs) -> BIState:
        """Create a minimal BIState for routing tests."""
        base: BIState = {
            "user_query": "",
            "session_id": "test",
            "plan": [],
            "metric_spec": None,
            "intent": "",
            "raw_data": None,
            "analysis": None,
            "narrative": None,
            "errors": [],
            "confidence": 1.0,
            "stream_events": [],
        }
        base.update(kwargs)
        return base

    def test_market_basket_routes_to_data_engineer(self):
        """Market basket intent routes to data_engineer."""
        state = self._make_state(intent="market_basket")
        assert _route_after_orchestrator(state) == "data_engineer"

    def test_huff_gravity_routes_to_data_engineer(self):
        """Huff gravity intent routes to data_engineer."""
        state = self._make_state(intent="huff_gravity")
        assert _route_after_orchestrator(state) == "data_engineer"

    def test_unknown_intent_routes_to_error(self):
        """Unknown intent routes to error_terminal."""
        state = self._make_state(intent="unknown")
        assert _route_after_orchestrator(state) == "error_terminal"

    def test_errors_route_to_error_terminal(self):
        """Any errors in state route to error_terminal regardless of intent."""
        error = ErrorEvent(
            node="orchestrator",
            error_type="undefined_metric",
            message="churn not defined",
            recoverable=False,
        )
        state = self._make_state(intent="market_basket", errors=[error])
        assert _route_after_orchestrator(state) == "error_terminal"


class TestDataEngineerRouting:
    """Test routing decisions from data_engineer node."""

    def _make_state(self, **kwargs) -> BIState:
        base: BIState = {
            "user_query": "",
            "session_id": "test",
            "plan": [],
            "metric_spec": None,
            "intent": "market_basket",
            "raw_data": None,
            "analysis": None,
            "narrative": None,
            "errors": [],
            "confidence": 1.0,
            "stream_events": [],
        }
        base.update(kwargs)
        return base

    def test_success_routes_to_data_scientist(self):
        """Successful data fetch routes to data_scientist."""
        state = self._make_state(raw_data={"transactions": [[]]})
        assert _route_after_data_engineer(state) == "data_scientist"

    def test_no_data_routes_to_error(self):
        """Missing raw_data routes to error_terminal."""
        state = self._make_state(raw_data=None)
        assert _route_after_data_engineer(state) == "error_terminal"

    def test_errors_route_to_error(self):
        """Errors route to error_terminal."""
        error = ErrorEvent(
            node="data_engineer",
            error_type="fetch_error",
            message="Cube unavailable",
            recoverable=False,
        )
        state = self._make_state(raw_data={"data": []}, errors=[error])
        assert _route_after_data_engineer(state) == "error_terminal"


class TestDataScientistRouting:
    """Test routing decisions from data_scientist node."""

    def _make_state(self, **kwargs) -> BIState:
        base: BIState = {
            "user_query": "",
            "session_id": "test",
            "plan": [],
            "metric_spec": None,
            "intent": "market_basket",
            "raw_data": {"transactions": [[]]},
            "analysis": None,
            "narrative": None,
            "errors": [],
            "confidence": 1.0,
            "stream_events": [],
        }
        base.update(kwargs)
        return base

    def test_success_routes_to_narrator(self):
        """Successful analysis routes to narrator."""
        state = self._make_state(analysis={"type": "market_basket", "results": []})
        assert _route_after_data_scientist(state) == "narrator"

    def test_no_analysis_routes_to_error(self):
        """Missing analysis routes to error_terminal."""
        state = self._make_state(analysis=None)
        assert _route_after_data_scientist(state) == "error_terminal"

    def test_errors_route_to_error(self):
        """Errors route to error_terminal."""
        error = ErrorEvent(
            node="data_scientist",
            error_type="model_error",
            message="Apriori failed",
            recoverable=False,
        )
        state = self._make_state(
            analysis={"type": "market_basket", "results": []},
            errors=[error],
        )
        assert _route_after_data_scientist(state) == "error_terminal"
