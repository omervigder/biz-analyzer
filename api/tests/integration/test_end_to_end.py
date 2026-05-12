"""Integration tests — require docker compose up (Cube + OSRM + API).

Run with: uv run pytest tests/integration/ -v
These tests hit real services and require ANTHROPIC_API_KEY.
"""

import os
import pytest
import httpx

API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT = 120.0  # LLM calls can be slow


@pytest.fixture
def api_client():
    return httpx.AsyncClient(base_url=API_URL, timeout=TIMEOUT)


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY not set",
)
class TestEndToEnd:
    """End-to-end integration tests for the three acceptance scenarios."""

    async def test_health(self, api_client):
        """API health endpoint responds."""
        async with api_client as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"
            assert data["graph_ready"] is True

    async def test_uc_b_market_basket(self, api_client):
        """UC-B: Market basket analysis produces insight cards."""
        async with api_client as client:
            # Start session
            resp = await client.post(
                "/api/chat",
                json={"message": "Which products should we co-merchandise with bread?"},
            )
            assert resp.status_code == 200
            session_id = resp.json()["session_id"]

            # Consume SSE stream
            result = await _consume_stream(client, session_id)

        assert result is not None
        assert "insight_cards" in result
        assert len(result["insight_cards"]) > 0
        # Should be market_basket type
        assert any(c["card_type"] == "market_basket" for c in result["insight_cards"])

    async def test_uc_c_huff_gravity(self, api_client):
        """UC-C: Site selection produces Huff gravity results."""
        async with api_client as client:
            resp = await client.post(
                "/api/chat",
                json={"message": "Where should we open store #21?"},
            )
            assert resp.status_code == 200
            session_id = resp.json()["session_id"]

            result = await _consume_stream(client, session_id)

        assert result is not None
        assert "insight_cards" in result
        assert len(result["insight_cards"]) > 0
        assert any(c["card_type"] == "huff_gravity" for c in result["insight_cards"])

    async def test_uc_negative_undefined_metric(self, api_client):
        """UC-Negative: Undefined metric triggers guardrail."""
        async with api_client as client:
            resp = await client.post(
                "/api/chat",
                json={"message": "Show me churn rate"},
            )
            assert resp.status_code == 200
            session_id = resp.json()["session_id"]

            result = await _consume_stream(client, session_id)

        assert result is not None
        assert "insight_cards" in result
        assert len(result["insight_cards"]) > 0
        # Should be error type
        error_card = result["insight_cards"][0]
        assert error_card["card_type"] == "error"
        # Should mention defined metrics
        summary = error_card.get("summary", "")
        assert "churn" in summary.lower() or "not defined" in summary.lower()


async def _consume_stream(client: httpx.AsyncClient, session_id: str) -> dict | None:
    """Consume SSE stream and return the final result event data."""
    import asyncio
    import json

    # Poll the stream endpoint (simplified for integration test)
    # In production, this would be a proper SSE client
    result = None

    async with client.stream("GET", f"/api/stream/{session_id}") as response:
        async for line in response.aiter_lines():
            if line.startswith("event: result"):
                # Next line should be data
                continue
            if line.startswith("data: ") and result is None:
                try:
                    data = json.loads(line[6:])
                    if "insight_cards" in data:
                        result = data
                except json.JSONDecodeError:
                    continue
            if line.startswith("event: done"):
                break

    return result


@pytest.mark.asyncio
class TestGuardrail:
    """Test structural guardrails."""

    async def test_duckdb_not_importable_in_api(self):
        """Verify duckdb is not installed in the API container.

        This test should be run inside the API container:
            docker compose exec api python -m pytest tests/integration/test_end_to_end.py::TestGuardrail
        """
        with pytest.raises(ModuleNotFoundError):
            import duckdb  # noqa: F401
