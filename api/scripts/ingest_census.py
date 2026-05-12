"""Ingest Census ACS 5-Year data for Chicago metro area into DuckDB.

Uses Census API to fetch block-group level population and income data.
Falls back to synthetic data if API is unavailable.

Usage:
    uv run python scripts/ingest_census.py
    uv run python scripts/ingest_census.py --api-key YOUR_CENSUS_API_KEY
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DB_PATH = DATA_DIR / "warehouse.duckdb"

# Chicago metro FIPS: Cook County (031), DuPage (043), Lake (097), Will (197), Kane (089)
ILLINOIS_FIPS = "17"
CHICAGO_COUNTIES = ["031", "043", "097", "197", "089"]


def fetch_from_api(api_key: str | None) -> list[tuple]:
    """Fetch Census ACS data from the API."""
    import requests

    base_url = "https://api.census.gov/data/2022/acs/acs5"
    records = []

    for county in CHICAGO_COUNTIES:
        params = {
            "get": "B01003_001E,B19013_001E,NAME",
            "for": "tract:*",
            "in": f"state:{ILLINOIS_FIPS} county:{county}",
        }
        if api_key:
            params["key"] = api_key

        try:
            resp = requests.get(base_url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            # First row is headers
            for row in data[1:]:
                population = int(row[0]) if row[0] else 0
                median_income = int(row[1]) if row[1] and row[1] != "-666666666" else 0
                state = row[3]
                county_fips = row[4]
                tract = row[5]
                geoid = f"{state}{county_fips}{tract}"

                # Approximate centroid (rough Chicago area)
                lat = 41.7 + np.random.uniform(0, 0.5)
                lon = -87.9 + np.random.uniform(0, 0.5)

                records.append((
                    geoid, state, county_fips, tract,
                    population, median_income, 0.0, lat, lon
                ))
        except Exception as e:
            print(f"  WARNING: Census API failed for county {county}: {e}")
            continue

    return records


def generate_synthetic_tracts() -> list[tuple]:
    """Generate synthetic census tract data for Chicago metro."""
    print("  Generating synthetic census tract data...")
    rng = np.random.default_rng(123)

    records = []
    tract_num = 1

    for county in CHICAGO_COUNTIES:
        num_tracts = rng.integers(40, 80)
        for _ in range(num_tracts):
            tract_fips = f"{tract_num:06d}"
            geoid = f"{ILLINOIS_FIPS}{county}{tract_fips}"

            population = int(rng.integers(1000, 12000))
            median_income = int(rng.normal(65000, 25000))
            median_income = max(20000, min(200000, median_income))
            land_area = round(rng.uniform(0.5, 15.0), 2)

            # Chicago metro bounding box
            lat = round(rng.uniform(41.6, 42.1), 6)
            lon = round(rng.uniform(-88.1, -87.5), 6)

            records.append((
                geoid, ILLINOIS_FIPS, county, tract_fips,
                population, median_income, land_area, lat, lon
            ))
            tract_num += 1

    return records


def main():
    parser = argparse.ArgumentParser(description="Ingest Census ACS data")
    parser.add_argument("--api-key", help="Census API key (optional)")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data only")
    args = parser.parse_args()

    conn = duckdb.connect(str(DB_PATH))

    try:
        if args.synthetic:
            records = generate_synthetic_tracts()
        else:
            records = fetch_from_api(args.api_key)
            if not records:
                print("  API returned no data, falling back to synthetic")
                records = generate_synthetic_tracts()

        # Insert into bronze
        conn.execute("DELETE FROM bronze.census_tracts")
        conn.executemany(
            "INSERT INTO bronze.census_tracts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            records,
        )

        # Build gold.demand_grid
        conn.execute("DELETE FROM gold.demand_grid")
        conn.execute("""
            INSERT INTO gold.demand_grid
            SELECT
                geoid, state_fips, county_fips, tract_fips,
                population, median_income, land_area_sqkm,
                centroid_lat, centroid_lon
            FROM bronze.census_tracts
        """)

        count = conn.execute("SELECT COUNT(*) FROM gold.demand_grid").fetchone()[0]
        print(f"\nCensus ingestion complete: {count} tracts in gold.demand_grid")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
