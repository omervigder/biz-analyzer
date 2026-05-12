"""Load mock data from mock_data/ folder into DuckDB warehouse.

This is the fastest path to a working demo — no external APIs needed.

Usage:
    cd api
    uv sync --extra scripts
    uv run python scripts/load_mock_data.py
"""

import json
from pathlib import Path

import duckdb

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MOCK_DIR = ROOT_DIR / "mock_data"
DATA_DIR = ROOT_DIR / "data"
DB_PATH = DATA_DIR / "warehouse.duckdb"


def load_mock_data():
    # Ensure data directory exists
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Initialize schema first
    print("Initializing database schema...")
    exec(open(Path(__file__).parent / "init_schema.py").read())

    conn = duckdb.connect(str(DB_PATH))

    try:
        # 1. Load products
        print("\nLoading products...")
        products = _read_json("products.json")
        conn.execute("DELETE FROM gold.product_dim")
        conn.executemany(
            "INSERT INTO gold.product_dim (product_id, product_name, department, aisle) VALUES (?, ?, ?, ?)",
            [(p["product_id"], p["product_name"], p["department"], p["aisle"]) for p in products],
        )
        print(f"  gold.product_dim: {len(products)} rows")

        # 2. Load stores
        print("Loading stores...")
        stores = _read_json("stores.json")
        conn.execute("DELETE FROM gold.store_dim")
        conn.executemany(
            """INSERT INTO gold.store_dim
               (store_id, name, lat, lon, floor_area_sqft, attraction_weight, region)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [(s["store_id"], s["name"], s["lat"], s["lon"],
              s["floor_area_sqft"], s["attraction_weight"], s["region"]) for s in stores],
        )
        print(f"  gold.store_dim: {len(stores)} rows")

        # 3. Load demand grid
        print("Loading demand grid...")
        grid = _read_json("demand_grid.json")
        conn.execute("DELETE FROM gold.demand_grid")
        conn.executemany(
            """INSERT INTO gold.demand_grid
               (geoid, state_fips, county_fips, tract_fips, population,
                median_income, land_area_sqkm, centroid_lat, centroid_lon)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [(g["geoid"], g["state_fips"], g["county_fips"], g["tract_fips"],
              g["population"], g["median_income"], g["land_area_sqkm"],
              g["centroid_lat"], g["centroid_lon"]) for g in grid],
        )
        print(f"  gold.demand_grid: {len(grid)} rows")

        # 4. Load competitors
        print("Loading competitors...")
        competitors = _read_json("competitors.json")
        conn.execute("DELETE FROM gold.competitors")
        conn.executemany(
            """INSERT INTO gold.competitors
               (osm_id, name, lat, lon, category, brand)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(c["osm_id"], c["name"], c["lat"], c["lon"],
              c["category"], c["brand"]) for c in competitors],
        )
        print(f"  gold.competitors: {len(competitors)} rows")

        # 5. Load orders (basket facts)
        print("Loading orders (this is the largest file)...")
        orders = _read_json("orders.json")
        conn.execute("DELETE FROM gold.basket_facts")
        conn.executemany(
            """INSERT INTO gold.basket_facts
               (order_id, user_id, product_id, product_name, department,
                aisle, order_dow, order_hour_of_day, reordered)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [(o["order_id"], o["user_id"], o["product_id"], o["product_name"],
              o["department"], o["aisle"], o["order_dow"],
              o["order_hour_of_day"], o["reordered"]) for o in orders],
        )
        unique_orders = len(set(o["order_id"] for o in orders))
        print(f"  gold.basket_facts: {len(orders)} line items, {unique_orders} unique orders")

        # Verify
        print("\n--- Verification ---")
        for table in ["product_dim", "store_dim", "demand_grid", "competitors", "basket_facts"]:
            count = conn.execute(f"SELECT COUNT(*) FROM gold.{table}").fetchone()[0]
            print(f"  gold.{table}: {count} rows")

        print("\nMock data loaded successfully!")
        print(f"Database: {DB_PATH}")

    finally:
        conn.close()


def _read_json(filename: str) -> list:
    filepath = MOCK_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Mock data file not found: {filepath}")
    with open(filepath) as f:
        return json.load(f)


if __name__ == "__main__":
    load_mock_data()
