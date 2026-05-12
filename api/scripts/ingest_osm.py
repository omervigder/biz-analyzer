"""Ingest retail POI data from OpenStreetMap Overpass API into DuckDB.

Fetches supermarkets and grocery stores in the Chicago metro area.
Falls back to synthetic data if Overpass is unavailable.

Usage:
    uv run python scripts/ingest_osm.py
    uv run python scripts/ingest_osm.py --synthetic
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DB_PATH = DATA_DIR / "warehouse.duckdb"

# Chicago metro bounding box (south, west, north, east)
CHICAGO_BBOX = "41.6,-88.1,42.1,-87.5"


def fetch_from_overpass() -> list[tuple]:
    """Fetch retail POIs from Overpass API."""
    import requests

    overpass_url = "https://overpass-api.de/api/interpreter"
    query = f"""
    [out:json][timeout:60];
    (
      node["shop"="supermarket"]({CHICAGO_BBOX});
      node["shop"="grocery"]({CHICAGO_BBOX});
      node["shop"="convenience"]({CHICAGO_BBOX});
    );
    out body;
    """

    try:
        resp = requests.post(overpass_url, data={"data": query}, timeout=90)
        resp.raise_for_status()
        data = resp.json()

        records = []
        for element in data.get("elements", []):
            osm_id = element["id"]
            tags = element.get("tags", {})
            name = tags.get("name", "Unknown")
            lat = element["lat"]
            lon = element["lon"]
            category = tags.get("shop", "retail")
            brand = tags.get("brand", "")

            records.append((osm_id, name, lat, lon, category, brand))

        return records

    except Exception as e:
        print(f"  WARNING: Overpass API failed: {e}")
        return []


def generate_synthetic_pois() -> list[tuple]:
    """Generate synthetic competitor POIs for Chicago metro."""
    print("  Generating synthetic competitor data...")
    rng = np.random.default_rng(456)

    brands = [
        "Jewel-Osco", "Mariano's", "Aldi", "Trader Joe's",
        "Whole Foods", "Walmart", "Target", "Costco",
        "Meijer", "Pete's Fresh Market", "Tony's Finer Foods",
    ]

    records = []
    for i in range(80):
        osm_id = 1000000 + i
        brand = rng.choice(brands)
        name = f"{brand} #{rng.integers(100, 999)}"
        lat = round(rng.uniform(41.65, 42.05), 6)
        lon = round(rng.uniform(-88.0, -87.55), 6)
        category = "supermarket"

        records.append((osm_id, name, lat, lon, category, brand))

    return records


def main():
    parser = argparse.ArgumentParser(description="Ingest OSM retail POI data")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data only")
    args = parser.parse_args()

    conn = duckdb.connect(str(DB_PATH))

    try:
        if args.synthetic:
            records = generate_synthetic_pois()
        else:
            records = fetch_from_overpass()
            if not records:
                print("  Falling back to synthetic data")
                records = generate_synthetic_pois()

        conn.execute("DELETE FROM bronze.osm_pois")
        conn.executemany(
            "INSERT INTO bronze.osm_pois VALUES (?, ?, ?, ?, ?, ?)", records
        )

        # Build gold.competitors
        conn.execute("DELETE FROM gold.competitors")
        conn.execute("""
            INSERT INTO gold.competitors
            SELECT osm_id, name, lat, lon, category, brand
            FROM bronze.osm_pois
        """)

        count = conn.execute("SELECT COUNT(*) FROM gold.competitors").fetchone()[0]
        print(f"\nOSM ingestion complete: {count} competitor POIs in gold.competitors")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
