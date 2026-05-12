"""OSRM drive-time matrix computation tool."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import numpy as np

from ..settings import settings

logger = logging.getLogger(__name__)


async def get_drive_time_matrix(
    origins: list[tuple[float, float]],
    destinations: list[tuple[float, float]],
) -> list[list[float]]:
    """Compute drive-time matrix between origins and destinations using OSRM.

    Args:
        origins: List of (lat, lon) tuples for origin points (stores)
        destinations: List of (lat, lon) tuples for destination points (tract centroids)

    Returns:
        2D list [origins x destinations] of drive times in minutes.
        Falls back to haversine distance estimate if OSRM is unavailable.
    """
    if not origins or not destinations:
        return []

    # OSRM table API has a limit on coordinates per request (~100)
    # For larger matrices, we batch requests
    batch_size = 50

    try:
        full_matrix: list[list[float]] = []

        for orig_batch_start in range(0, len(origins), batch_size):
            orig_batch = origins[orig_batch_start:orig_batch_start + batch_size]

            batch_rows: list[list[float]] = [[] for _ in range(len(orig_batch))]

            for dest_batch_start in range(0, len(destinations), batch_size):
                dest_batch = destinations[dest_batch_start:dest_batch_start + batch_size]

                # Build coordinate string: lon,lat;lon,lat;...
                # OSRM expects lon,lat order (not lat,lon)
                all_coords = []
                for lat, lon in orig_batch:
                    all_coords.append(f"{lon},{lat}")
                for lat, lon in dest_batch:
                    all_coords.append(f"{lon},{lat}")

                coords_str = ";".join(all_coords)
                num_origins = len(orig_batch)

                # Source indices are the first N coordinates
                sources = ";".join(str(i) for i in range(num_origins))
                # Destination indices are the rest
                destinations_idx = ";".join(
                    str(i) for i in range(num_origins, num_origins + len(dest_batch))
                )

                url = (
                    f"{settings.osrm_base_url}/table/v1/driving/{coords_str}"
                    f"?sources={sources}&destinations={destinations_idx}"
                    f"&annotations=duration"
                )

                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.get(url)

                if response.status_code == 200:
                    data = response.json()
                    durations = data.get("durations", [])

                    for i, row in enumerate(durations):
                        # Convert seconds to minutes
                        minutes = [
                            round(d / 60.0, 1) if d is not None else 999.0
                            for d in row
                        ]
                        batch_rows[i].extend(minutes)
                else:
                    logger.warning(
                        f"OSRM table request failed: {response.status_code}, using fallback"
                    )
                    # Fallback: estimate using haversine
                    for i, (olat, olon) in enumerate(orig_batch):
                        for dlat, dlon in dest_batch:
                            dist_km = _haversine(olat, olon, dlat, dlon)
                            # Rough estimate: 40 km/h average urban speed
                            batch_rows[i].append(round(dist_km / 40.0 * 60.0, 1))

            full_matrix.extend(batch_rows)

        return full_matrix

    except Exception as e:
        logger.warning(f"OSRM unavailable ({e}), using haversine fallback")
        return _fallback_matrix(origins, destinations)


def _fallback_matrix(
    origins: list[tuple[float, float]],
    destinations: list[tuple[float, float]],
) -> list[list[float]]:
    """Compute approximate drive times using haversine distance."""
    matrix = []
    for olat, olon in origins:
        row = []
        for dlat, dlon in destinations:
            dist_km = _haversine(olat, olon, dlat, dlon)
            # Rough estimate: 40 km/h average urban speed
            drive_min = round(dist_km / 40.0 * 60.0, 1)
            row.append(drive_min)
        matrix.append(row)
    return matrix


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute haversine distance in km between two lat/lon points."""
    R = 6371.0  # Earth radius in km
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return float(R * c)
