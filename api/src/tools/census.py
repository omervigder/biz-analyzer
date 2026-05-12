"""Census ACS API tool for fetching demographic data."""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

CENSUS_BASE_URL = "https://api.census.gov/data/2022/acs/acs5"


async def fetch_tract_demographics(
    state_fips: str,
    county_fips: str,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch Census ACS tract-level demographics.

    Args:
        state_fips: State FIPS code (e.g., "17" for Illinois)
        county_fips: County FIPS code (e.g., "031" for Cook County)
        api_key: Optional Census API key for higher rate limits

    Returns:
        List of tract dicts with keys: geoid, population, median_income, tract_fips
    """
    params: dict[str, str] = {
        "get": "B01003_001E,B19013_001E,NAME",
        "for": "tract:*",
        "in": f"state:{state_fips} county:{county_fips}",
    }
    if api_key:
        params["key"] = api_key

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(CENSUS_BASE_URL, params=params)

        if response.status_code != 200:
            logger.error(f"Census API failed: {response.status_code} - {response.text}")
            return []

        data = response.json()
        if len(data) < 2:
            return []

        # First row is headers
        tracts = []
        for row in data[1:]:
            population = int(row[0]) if row[0] and row[0] != "null" else 0
            median_income = int(row[1]) if row[1] and row[1] not in ("null", "-666666666") else 0
            state = row[3]
            county = row[4]
            tract = row[5]

            tracts.append({
                "geoid": f"{state}{county}{tract}",
                "state_fips": state,
                "county_fips": county,
                "tract_fips": tract,
                "population": population,
                "median_income": median_income,
            })

        logger.info(f"Census API returned {len(tracts)} tracts for {state_fips}/{county_fips}")
        return tracts

    except Exception as e:
        logger.error(f"Census API error: {e}")
        return []
