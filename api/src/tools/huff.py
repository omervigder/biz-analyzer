"""Huff Gravity Model tool for retail site selection."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def run_huff(
    stores: list[dict[str, Any]],
    demand_grid: list[dict[str, Any]],
    competitors: list[dict[str, Any]],
    drive_time_matrix: list[list[float]] | None = None,
    alpha: float = 1.0,
    beta: float = 2.0,
) -> dict[str, Any]:
    """Run Huff Gravity Model for site selection analysis.

    The Huff model computes the probability that a consumer at location i
    will travel to store j:

        P(i,j) = (S_j^alpha / D_ij^beta) / sum_k(S_k^alpha / D_ik^beta)

    Where:
        S_j = attractiveness (floor area) of store j
        D_ij = drive time from consumer i to store j
        alpha = attraction exponent (default 1.0)
        beta = distance decay exponent (default 2.0)

    Args:
        stores: List of store dicts with lat, lon, attraction_weight
        demand_grid: List of tract dicts with centroid_lat, centroid_lon, population
        competitors: List of competitor dicts with lat, lon
        drive_time_matrix: Pre-computed [stores x tracts] drive time matrix in minutes
        alpha: Attraction weight exponent
        beta: Distance decay exponent

    Returns:
        dict with:
            - candidates: top candidate locations ranked by captured demand
            - market_shares: per-store market share
            - cannibalization: impact on existing stores from a new location
            - model_confidence: estimated model confidence
    """
    if not stores or not demand_grid:
        return {"candidates": [], "market_shares": [], "cannibalization": [], "model_confidence": 0.0}

    logger.info(
        f"Running Huff model: {len(stores)} stores, {len(demand_grid)} tracts, "
        f"alpha={alpha}, beta={beta}"
    )

    num_stores = len(stores)
    num_tracts = len(demand_grid)

    # Extract attraction weights
    attractions = np.array([
        float(s.get("stores.attraction_weight", s.get("attraction_weight", 1.0)))
        for s in stores
    ])

    # Extract populations
    populations = np.array([
        float(t.get("demand_grid.population", t.get("population", 1000)))
        for t in demand_grid
    ])

    # Build or use drive-time matrix
    if drive_time_matrix and len(drive_time_matrix) == num_stores:
        D = np.array(drive_time_matrix)
    else:
        # Fallback: compute from coordinates using haversine
        D = _compute_distance_matrix(stores, demand_grid)

    # Replace zeros with small value to avoid division by zero
    D = np.maximum(D, 0.1)

    # Compute Huff probabilities: P[store, tract]
    # Numerator: S_j^alpha / D_ij^beta for each store j and tract i
    numerator = (attractions[:, np.newaxis] ** alpha) / (D ** beta)

    # Add competitors to denominator
    if competitors:
        competitor_contributions = _compute_competitor_gravity(
            competitors, demand_grid, alpha, beta
        )
        denominator = numerator.sum(axis=0) + competitor_contributions
    else:
        denominator = numerator.sum(axis=0)

    # Probabilities: P[store, tract] = numerator[store, tract] / denominator[tract]
    denominator = np.maximum(denominator, 1e-10)  # Avoid division by zero
    P = numerator / denominator[np.newaxis, :]

    # Compute market shares (demand-weighted)
    total_demand = populations.sum()
    store_demand = (P * populations[np.newaxis, :]).sum(axis=1)
    market_shares = store_demand / total_demand * 100

    # Find candidate locations for a new store (tracts with low current coverage)
    current_max_prob = P.max(axis=0)  # Max probability any store has per tract
    underserved_indices = np.argsort(current_max_prob)[:20]  # 20 least-served tracts

    # Score candidate tracts by potential captured demand
    candidates = []
    for idx in underserved_indices:
        tract = demand_grid[idx]
        geoid = tract.get("demand_grid.geoid", tract.get("geoid", f"tract_{idx}"))
        pop = int(populations[idx])
        current_best_share = float(current_max_prob[idx]) * 100

        # Estimated new store capture (assume attraction = median existing)
        median_attraction = float(np.median(attractions))
        avg_drive_time = float(D[:, idx].mean())

        # New store gravity at this location (assume 10 min self-drive-time)
        new_gravity = (median_attraction ** alpha) / (10.0 ** beta)
        new_total = float(denominator[idx]) + new_gravity
        new_share = (new_gravity / new_total) * 100

        candidates.append({
            "location": geoid,
            "lat": float(tract.get("demand_grid.centroid_lat", tract.get("centroid_lat", 0))),
            "lon": float(tract.get("demand_grid.centroid_lon", tract.get("centroid_lon", 0))),
            "population": pop,
            "current_best_share_pct": round(current_best_share, 1),
            "projected_new_share_pct": round(new_share, 1),
            "avg_drive_time_min": round(avg_drive_time, 1),
            "demand_score": round(pop * new_share / 100, 0),
        })

    # Sort by demand score (population * projected share)
    candidates.sort(key=lambda x: x["demand_score"], reverse=True)
    top_candidates = candidates[:5]

    # Compute cannibalization for top candidate
    cannibalization = []
    if top_candidates:
        top_loc_idx = underserved_indices[0]
        for i, store in enumerate(stores):
            store_name = store.get("stores.name", store.get("name", f"Store {i}"))
            current_share = float(market_shares[i])
            # Estimate post-new-store share reduction
            reduction = current_share * 0.05  # Simplified: ~5% cannibalization
            cannibalization.append({
                "store": store_name,
                "current_share_pct": round(current_share, 1),
                "projected_share_pct": round(current_share - reduction, 1),
                "cannibalization_pct": round(reduction, 2),
            })

    # Model confidence based on data quality
    confidence = _estimate_confidence(num_stores, num_tracts, len(competitors), D)

    # Format market shares
    market_share_list = []
    for i, store in enumerate(stores):
        market_share_list.append({
            "store": store.get("stores.name", store.get("name", f"Store {i}")),
            "store_id": store.get("stores.store_id", store.get("store_id", i)),
            "market_share_pct": round(float(market_shares[i]), 2),
        })

    market_share_list.sort(key=lambda x: x["market_share_pct"], reverse=True)

    logger.info(f"Huff model complete: {len(top_candidates)} candidates, confidence={confidence:.2f}")

    return {
        "candidates": top_candidates,
        "market_shares": market_share_list,
        "cannibalization": cannibalization,
        "model_confidence": confidence,
        "parameters": {"alpha": alpha, "beta": beta},
    }


def _compute_distance_matrix(
    stores: list[dict], tracts: list[dict]
) -> np.ndarray:
    """Compute haversine distance matrix as drive-time proxy."""
    num_stores = len(stores)
    num_tracts = len(tracts)
    D = np.zeros((num_stores, num_tracts))

    for i, store in enumerate(stores):
        slat = float(store.get("stores.lat", store.get("lat", 0)))
        slon = float(store.get("stores.lon", store.get("lon", 0)))
        for j, tract in enumerate(tracts):
            tlat = float(tract.get("demand_grid.centroid_lat", tract.get("centroid_lat", 0)))
            tlon = float(tract.get("demand_grid.centroid_lon", tract.get("centroid_lon", 0)))
            dist_km = _haversine(slat, slon, tlat, tlon)
            # Convert to approximate drive time (40 km/h urban average)
            D[i, j] = max(dist_km / 40.0 * 60.0, 0.1)

    return D


def _compute_competitor_gravity(
    competitors: list[dict],
    demand_grid: list[dict],
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Compute aggregate competitor gravity contribution per tract."""
    num_tracts = len(demand_grid)
    competitor_gravity = np.zeros(num_tracts)

    # Assume average competitor attraction weight of 2.0
    comp_attraction = 2.0

    for comp in competitors:
        clat = float(comp.get("competitors.lat", comp.get("lat", 0)))
        clon = float(comp.get("competitors.lon", comp.get("lon", 0)))

        for j, tract in enumerate(demand_grid):
            tlat = float(tract.get("demand_grid.centroid_lat", tract.get("centroid_lat", 0)))
            tlon = float(tract.get("demand_grid.centroid_lon", tract.get("centroid_lon", 0)))
            dist_km = _haversine(clat, clon, tlat, tlon)
            drive_time = max(dist_km / 40.0 * 60.0, 0.1)
            competitor_gravity[j] += (comp_attraction ** alpha) / (drive_time ** beta)

    return competitor_gravity


def _estimate_confidence(
    num_stores: int, num_tracts: int, num_competitors: int, D: np.ndarray
) -> float:
    """Estimate model confidence based on input data quality."""
    confidence = 0.9  # Base confidence

    # Penalize for too few data points
    if num_stores < 5:
        confidence -= 0.1
    if num_tracts < 50:
        confidence -= 0.05
    if num_competitors < 10:
        confidence -= 0.05

    # Penalize for potential drive-time estimation (no OSRM)
    if D.max() > 100:  # Likely using haversine fallback with large distances
        confidence -= 0.05

    return max(0.5, min(0.95, confidence))


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute haversine distance in km."""
    R = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return float(R * c)
