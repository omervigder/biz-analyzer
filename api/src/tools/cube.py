"""Cube.js REST API query tool — the only data access path for the API container.

Falls back to loading from mock_data/ JSON files when Cube.js is unavailable (local dev).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx

from ..settings import settings

logger = logging.getLogger(__name__)

# Path to mock data directory (relative to project root)
MOCK_DATA_DIR = Path(__file__).parent.parent.parent.parent / "mock_data"


async def cube_query(
    cube: str,
    measures: list[str],
    dimensions: list[str],
    filters: dict[str, Any] | None = None,
    time_dimension: str | None = None,
    limit: int = 50000,
) -> dict[str, Any] | None:
    """Query the Cube.js REST API.

    Args:
        cube: Name of the cube to query (e.g., "transactions")
        measures: List of measure names (e.g., ["transactions.basket_count"])
        dimensions: List of dimension names (e.g., ["transactions.product_name"])
        filters: Optional filters as {dimension: value} pairs
        time_dimension: Optional time dimension for time-series queries
        limit: Maximum rows to return (default 50000)

    Returns:
        dict with "data" key containing list of result rows, or None on failure
    """
    url = f"{settings.cube_api_url}/cubejs-api/v1/load"

    # Build Cube.js query payload
    query: dict[str, Any] = {}

    if measures:
        query["measures"] = measures
    if dimensions:
        query["dimensions"] = dimensions
    if limit:
        query["limit"] = limit

    # Convert simple filters to Cube.js filter format
    if filters:
        cube_filters = []
        for dim, value in filters.items():
            if isinstance(value, list):
                cube_filters.append({
                    "member": dim,
                    "operator": "equals",
                    "values": [str(v) for v in value],
                })
            else:
                cube_filters.append({
                    "member": dim,
                    "operator": "equals",
                    "values": [str(value)],
                })
        if cube_filters:
            query["filters"] = cube_filters

    if time_dimension:
        query["timeDimensions"] = [{
            "dimension": time_dimension,
            "granularity": "day",
        }]

    payload = {"query": query}

    logger.info(f"Cube query: {cube} | measures={measures} | dims={dimensions}")

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                url,
                json=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": settings.cubejs_api_secret,
                },
            )

            if response.status_code == 200:
                result = response.json()
                data = result.get("data", [])
                logger.info(f"Cube query returned {len(data)} rows")
                return {"data": data}
            else:
                logger.error(
                    f"Cube query failed: {response.status_code} - {response.text}"
                )
                return None

    except httpx.TimeoutException:
        logger.warning("Cube query timed out, trying mock data fallback")
        return _mock_fallback(cube, dimensions)
    except (httpx.ConnectError, httpx.ConnectTimeout, OSError) as e:
        logger.warning(f"Cube unavailable ({e}), using mock data fallback")
        return _mock_fallback(cube, dimensions)
    except Exception as e:
        logger.error(f"Cube query error: {e}")
        return _mock_fallback(cube, dimensions)


async def cube_meta() -> dict[str, Any] | None:
    """Fetch Cube.js metadata (available cubes, measures, dimensions).

    Used by the orchestrator for metric validation.
    """
    url = f"{settings.cube_api_url}/cubejs-api/v1/meta"

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                url,
                headers={"Authorization": settings.cubejs_api_secret},
            )

            if response.status_code == 200:
                return response.json()
            else:
                logger.error(f"Cube meta failed: {response.status_code}")
                return None

    except Exception as e:
        logger.error(f"Cube meta error: {e}")
        return None


def _mock_fallback(cube: str, dimensions: list[str]) -> dict[str, Any] | None:
    """Load data from mock JSON files when Cube.js is unavailable.

    Maps cube names to mock data files:
        transactions -> orders.json
        stores -> stores.json
        products -> products.json
        demand_grid -> demand_grid.json
        competitors -> competitors.json
    """
    cube_to_file = {
        "transactions": "orders.json",
        "stores": "stores.json",
        "products": "products.json",
        "demand_grid": "demand_grid.json",
        "competitors": "competitors.json",
        "daily_sales": "daily_sales.json",
        "reviews": "reviews.json",
        "customer_transactions": "customer_transactions.json",
    }

    file_name = cube_to_file.get(cube)
    if not file_name:
        logger.warning(f"No mock data for cube: {cube}")
        return None

    mock_file = MOCK_DATA_DIR / file_name
    if not mock_file.exists():
        logger.warning(f"Mock data file not found: {mock_file}")
        return None

    try:
        with open(mock_file) as f:
            raw_data = json.load(f)

        # Remap keys to match Cube.js dimension format (cube.field)
        if raw_data and isinstance(raw_data, list) and dimensions:
            # Determine prefix from dimensions
            prefix = ""
            for dim in dimensions:
                if "." in dim:
                    prefix = dim.split(".")[0] + "."
                    break

            if prefix:
                # Add prefix to keys that don't have one
                remapped = []
                for row in raw_data:
                    new_row = {}
                    for k, v in row.items():
                        if "." not in k:
                            new_row[f"{prefix}{k}"] = v
                        else:
                            new_row[k] = v
                    remapped.append(new_row)
                raw_data = remapped

        logger.info(f"Mock fallback loaded {len(raw_data)} rows for cube '{cube}'")
        return {"data": raw_data}

    except Exception as e:
        logger.error(f"Mock fallback failed for {cube}: {e}")
        return None
