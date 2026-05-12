"""Unit tests for the Cube.js query tool (mocked HTTP)."""

import pytest
import httpx
from unittest.mock import AsyncMock, patch

from src.tools.cube import cube_query, cube_meta


@pytest.mark.asyncio
class TestCubeQuery:
    """Tests for cube_query with mocked HTTP responses."""

    async def test_successful_query(self):
        """Successful Cube query returns data."""
        mock_response = httpx.Response(
            status_code=200,
            json={"data": [{"transactions.basket_count": 1234}]},
        )

        with patch("src.tools.cube.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_response
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await cube_query(
                cube="transactions",
                measures=["transactions.basket_count"],
                dimensions=[],
            )

        assert result is not None
        assert "data" in result
        assert result["data"][0]["transactions.basket_count"] == 1234

    async def test_query_with_filters(self):
        """Filters are properly formatted in the request."""
        mock_response = httpx.Response(
            status_code=200,
            json={"data": []},
        )

        with patch("src.tools.cube.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_response
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await cube_query(
                cube="transactions",
                measures=["transactions.basket_count"],
                dimensions=["transactions.department"],
                filters={"transactions.department": "bakery"},
            )

            # Verify the POST was called with correct filter format
            call_kwargs = mock_client.post.call_args
            payload = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            query = payload["query"]
            assert "filters" in query
            assert query["filters"][0]["member"] == "transactions.department"
            assert query["filters"][0]["values"] == ["bakery"]

    async def test_http_error_returns_none(self):
        """HTTP error returns None."""
        mock_response = httpx.Response(status_code=500, text="Internal Server Error")

        with patch("src.tools.cube.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_response
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await cube_query(
                cube="transactions",
                measures=["transactions.basket_count"],
                dimensions=[],
            )

        assert result is None

    async def test_timeout_returns_none(self):
        """Timeout returns None."""
        with patch("src.tools.cube.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.side_effect = httpx.TimeoutException("timeout")
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await cube_query(
                cube="transactions",
                measures=["transactions.basket_count"],
                dimensions=[],
            )

        assert result is None


@pytest.mark.asyncio
class TestCubeMeta:
    """Tests for cube_meta endpoint."""

    async def test_successful_meta(self):
        """Successful meta request returns cube definitions."""
        mock_response = httpx.Response(
            status_code=200,
            json={"cubes": [{"name": "transactions"}, {"name": "stores"}]},
        )

        with patch("src.tools.cube.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_response
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await cube_meta()

        assert result is not None
        assert "cubes" in result
        assert len(result["cubes"]) == 2
