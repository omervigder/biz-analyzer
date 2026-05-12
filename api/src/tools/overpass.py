"""Overpass API tool for fetching retail POIs from OpenStreetMap."""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

OVERPASS_URL = "https://overpass-api.de/api/interpreter"


async def query_retail_pois(
    bbox: tuple[float, float, float, float],
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Query Overpass API for retail POIs within a bounding box.

    Args:
        bbox: (south, west, north, east) bounding box
        categories: List of OSM shop categories (default: supermarket, grocery)

    Returns:
        List of POI dicts with keys: osm_id, name, lat, lon, category, brand
    """
    if categories is None:
        categories = ["supermarket", "grocery"]

    south, west, north, east = bbox
    bbox_str = f"{south},{west},{north},{east}"

    # Build Overpass query
    shop_filters = "\n".join(
        f'  node["shop"="{cat}"]({bbox_str});' for cat in categories
    )

    query = f"""
[out:json][timeout:60];
(
{shop_filters}
);
out body;
"""

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(
                OVERPASS_URL,
                data={"data": query},
            )

        if response.status_code != 200:
            logger.error(f"Overpass API failed: {response.status_code}")
            return []

        data = response.json()
        pois = []

        for element in data.get("elements", []):
            tags = element.get("tags", {})
            pois.append({
                "osm_id": element["id"],
                "name": tags.get("name", "Unknown"),
                "lat": element["lat"],
                "lon": element["lon"],
                "category": tags.get("shop", "retail"),
                "brand": tags.get("brand", ""),
            })

        logger.info(f"Overpass returned {len(pois)} POIs")
        return pois

    except Exception as e:
        logger.error(f"Overpass query failed: {e}")
        return []
