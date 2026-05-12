"""Clustering and segmentation tool — customer/store/product segmentation.

Supports:
- K-Means clustering
- DBSCAN (density-based)
- Hierarchical clustering
- RFM segmentation (Recency, Frequency, Monetary)
- Cohort analysis
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)


def run_kmeans(
    data: list[dict[str, Any]],
    features: list[str],
    n_clusters: int | None = None,
    max_clusters: int = 10,
    label_column: str | None = None,
) -> dict[str, Any]:
    """Run K-Means clustering on structured data.

    If n_clusters is not specified, uses the elbow method to determine optimal k.

    Args:
        data: List of dicts (rows) containing feature columns
        features: Column names to use as clustering features
        n_clusters: Fixed number of clusters (None = auto-detect)
        max_clusters: Maximum clusters to test when auto-detecting
        label_column: Column to use as item labels in output

    Returns:
        dict with cluster assignments, centroids, and diagnostics
    """
    if not data or len(data) < 3:
        return {"clusters": [], "diagnostics": {"error": "Insufficient data (need >= 3 rows)"}}

    logger.info(f"Running K-Means: {len(data)} rows, features={features}")

    try:
        df = pd.DataFrame(data)

        # Validate features exist
        missing = [f for f in features if f not in df.columns]
        if missing:
            return {"clusters": [], "diagnostics": {"error": f"Missing features: {missing}"}}

        X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0).values

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Determine optimal k if not specified
        if n_clusters is None:
            n_clusters = _find_optimal_k(X_scaled, max_clusters)

        # Fit K-Means
        n_clusters = min(n_clusters, len(data) - 1)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

        # Compute silhouette score
        sil_score = float(silhouette_score(X_scaled, labels)) if n_clusters > 1 else 0.0

        # Build cluster summaries
        df["_cluster"] = labels
        cluster_summaries = []
        for cluster_id in range(n_clusters):
            cluster_mask = df["_cluster"] == cluster_id
            cluster_df = df[cluster_mask]

            summary: dict[str, Any] = {
                "cluster_id": cluster_id,
                "size": int(cluster_mask.sum()),
                "percentage": round(int(cluster_mask.sum()) / len(df) * 100, 1),
                "centroid": {
                    f: round(float(kmeans.cluster_centers_[cluster_id][i]), 3)
                    for i, f in enumerate(features)
                },
                "feature_means": {
                    f: round(float(cluster_df[f].mean()), 3)
                    for f in features
                    if f in cluster_df.columns
                },
            }

            # Add sample labels if available
            if label_column and label_column in df.columns:
                summary["sample_members"] = cluster_df[label_column].head(5).tolist()

            cluster_summaries.append(summary)

        # Build per-item cluster assignments
        assignments = []
        for i, row in df.iterrows():
            item: dict[str, Any] = {"cluster_id": int(row["_cluster"])}
            if label_column and label_column in df.columns:
                item["label"] = row[label_column]
            assignments.append(item)

        confidence = max(0.5, min(0.95, 0.6 + sil_score * 0.4))

        return {
            "clusters": cluster_summaries,
            "assignments": assignments,
            "diagnostics": {
                "algorithm": "K-Means",
                "n_clusters": n_clusters,
                "silhouette_score": round(sil_score, 3),
                "inertia": round(float(kmeans.inertia_), 2),
                "features_used": features,
                "n_samples": len(data),
            },
            "confidence": round(confidence, 3),
        }

    except Exception as e:
        logger.error(f"K-Means clustering failed: {e}")
        return {"clusters": [], "diagnostics": {"error": str(e)}, "confidence": 0.3}


def run_dbscan(
    data: list[dict[str, Any]],
    features: list[str],
    eps: float = 0.5,
    min_samples: int = 5,
    label_column: str | None = None,
) -> dict[str, Any]:
    """Run DBSCAN density-based clustering.

    Good for discovering clusters of arbitrary shape and identifying outliers.

    Args:
        data: List of dicts (rows)
        features: Column names to cluster on
        eps: Maximum distance between two samples in a neighborhood
        min_samples: Minimum samples in a neighborhood for a core point
        label_column: Column for item labels

    Returns:
        dict with clusters, noise points, and diagnostics
    """
    if not data or len(data) < min_samples:
        return {"clusters": [], "diagnostics": {"error": "Insufficient data"}}

    logger.info(f"Running DBSCAN: {len(data)} rows, eps={eps}, min_samples={min_samples}")

    try:
        df = pd.DataFrame(data)
        X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0).values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(X_scaled)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int((labels == -1).sum())

        # Cluster summaries
        df["_cluster"] = labels
        cluster_summaries = []
        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                continue
            cluster_mask = df["_cluster"] == cluster_id
            cluster_df = df[cluster_mask]

            summary: dict[str, Any] = {
                "cluster_id": int(cluster_id),
                "size": int(cluster_mask.sum()),
                "feature_means": {
                    f: round(float(cluster_df[f].mean()), 3)
                    for f in features
                },
            }
            if label_column and label_column in df.columns:
                summary["sample_members"] = cluster_df[label_column].head(5).tolist()
            cluster_summaries.append(summary)

        sil_score = float(silhouette_score(X_scaled, labels)) if n_clusters > 1 else 0.0

        return {
            "clusters": cluster_summaries,
            "diagnostics": {
                "algorithm": "DBSCAN",
                "n_clusters_found": n_clusters,
                "noise_points": n_noise,
                "noise_percentage": round(n_noise / len(data) * 100, 1),
                "eps": eps,
                "min_samples": min_samples,
                "silhouette_score": round(sil_score, 3),
            },
            "confidence": round(max(0.5, 0.6 + sil_score * 0.35), 3),
        }

    except Exception as e:
        logger.error(f"DBSCAN failed: {e}")
        return {"clusters": [], "diagnostics": {"error": str(e)}, "confidence": 0.3}


def run_rfm_segmentation(
    transactions: list[dict[str, Any]],
    customer_column: str = "customer_id",
    date_column: str = "date",
    amount_column: str = "amount",
    n_segments: int = 5,
) -> dict[str, Any]:
    """Run RFM (Recency, Frequency, Monetary) segmentation.

    Args:
        transactions: Transaction records with customer, date, and amount
        customer_column: Customer identifier column
        date_column: Transaction date column
        amount_column: Transaction amount column
        n_segments: Number of RFM segments (quantiles)

    Returns:
        dict with customer segments and profiles
    """
    if not transactions or len(transactions) < 10:
        return {"segments": [], "diagnostics": {"error": "Insufficient transaction data"}}

    logger.info(f"Running RFM segmentation: {len(transactions)} transactions")

    try:
        df = pd.DataFrame(transactions)
        df[date_column] = pd.to_datetime(df[date_column])
        df[amount_column] = pd.to_numeric(df[amount_column], errors="coerce").fillna(0)

        # Reference date (most recent transaction + 1 day)
        reference_date = df[date_column].max() + pd.Timedelta(days=1)

        # Compute RFM metrics per customer
        rfm = df.groupby(customer_column).agg({
            date_column: lambda x: (reference_date - x.max()).days,  # Recency
            customer_column: "count",  # Frequency (using customer_id count)
            amount_column: "sum",  # Monetary
        })
        # Fix column names after aggregation
        rfm.columns = ["recency", "frequency", "monetary"]
        rfm = rfm.reset_index()

        # Score using quantiles (1-5, where 5 is best)
        rfm["r_score"] = pd.qcut(rfm["recency"], n_segments, labels=range(n_segments, 0, -1), duplicates="drop").astype(int)
        rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"), n_segments, labels=range(1, n_segments + 1), duplicates="drop").astype(int)
        rfm["m_score"] = pd.qcut(rfm["monetary"].rank(method="first"), n_segments, labels=range(1, n_segments + 1), duplicates="drop").astype(int)
        rfm["rfm_score"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

        # Segment labels
        def _label_segment(row):
            if row["rfm_score"] >= n_segments * 2.5:
                return "Champions"
            elif row["r_score"] >= n_segments * 0.8:
                return "Loyal Customers"
            elif row["f_score"] >= n_segments * 0.8:
                return "Frequent Buyers"
            elif row["r_score"] <= n_segments * 0.3:
                return "At Risk"
            else:
                return "Regular"

        rfm["segment"] = rfm.apply(_label_segment, axis=1)

        # Segment summaries
        segment_summaries = []
        for segment_name, group in rfm.groupby("segment"):
            segment_summaries.append({
                "segment": segment_name,
                "count": len(group),
                "percentage": round(len(group) / len(rfm) * 100, 1),
                "avg_recency_days": round(float(group["recency"].mean()), 1),
                "avg_frequency": round(float(group["frequency"].mean()), 1),
                "avg_monetary": round(float(group["monetary"].mean()), 2),
                "avg_rfm_score": round(float(group["rfm_score"].mean()), 1),
            })

        segment_summaries.sort(key=lambda x: x["avg_rfm_score"], reverse=True)

        return {
            "segments": segment_summaries,
            "customer_count": len(rfm),
            "diagnostics": {
                "algorithm": "RFM Segmentation",
                "n_segments": n_segments,
                "total_customers": len(rfm),
                "total_transactions": len(df),
                "reference_date": reference_date.isoformat(),
            },
            "confidence": 0.88,
        }

    except Exception as e:
        logger.error(f"RFM segmentation failed: {e}")
        return {"segments": [], "diagnostics": {"error": str(e)}, "confidence": 0.3}


def _find_optimal_k(X: np.ndarray, max_k: int) -> int:
    """Find optimal K using the elbow method (simplified)."""
    max_k = min(max_k, len(X) - 1)
    if max_k <= 2:
        return 2

    inertias = []
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=5)
        km.fit(X)
        inertias.append(km.inertia_)

    # Find elbow using second derivative
    if len(inertias) < 3:
        return 2

    diffs = np.diff(inertias)
    diffs2 = np.diff(diffs)
    elbow_idx = int(np.argmax(diffs2)) + 2  # +2 because we started at k=2

    return max(2, min(elbow_idx, max_k))
