"""Seed synthetic store locations in the Chicago metro area.

Creates 20 stores with realistic coordinates and attributes for the Huff gravity model.

Usage:
    uv run python scripts/seed_stores.py
"""

from pathlib import Path

import duckdb

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DB_PATH = DATA_DIR / "warehouse.duckdb"

# 20 stores spread across Chicago metro
STORES = [
    (1, "Downtown Flagship", 41.8827, -87.6233, 45000, 4.5, "Chicago-Central"),
    (2, "Lincoln Park", 41.9214, -87.6513, 32000, 3.5, "Chicago-North"),
    (3, "Lakeview", 41.9430, -87.6530, 28000, 3.2, "Chicago-North"),
    (4, "Hyde Park", 41.7943, -87.5907, 25000, 2.8, "Chicago-South"),
    (5, "Wicker Park", 41.9088, -87.6796, 22000, 3.0, "Chicago-West"),
    (6, "Evanston", 42.0451, -87.6877, 35000, 3.8, "North-Suburbs"),
    (7, "Oak Park", 41.8850, -87.7845, 30000, 3.3, "West-Suburbs"),
    (8, "Naperville", 41.7508, -88.1535, 42000, 4.2, "West-Suburbs"),
    (9, "Schaumburg", 42.0334, -88.0834, 38000, 4.0, "NW-Suburbs"),
    (10, "Orland Park", 41.6303, -87.8539, 36000, 3.7, "South-Suburbs"),
    (11, "Skokie", 42.0324, -87.7416, 27000, 3.0, "North-Suburbs"),
    (12, "Arlington Heights", 42.0884, -87.9806, 33000, 3.5, "NW-Suburbs"),
    (13, "Downers Grove", 41.7959, -88.0112, 29000, 3.2, "West-Suburbs"),
    (14, "Tinley Park", 41.5731, -87.7845, 31000, 3.3, "South-Suburbs"),
    (15, "Glenview", 42.0697, -87.7878, 26000, 2.9, "North-Suburbs"),
    (16, "Joliet", 41.5250, -88.0817, 40000, 4.0, "SW-Suburbs"),
    (17, "Waukegan", 42.3636, -87.8448, 24000, 2.7, "Far-North"),
    (18, "Aurora", 41.7606, -88.3201, 37000, 3.8, "Far-West"),
    (19, "Elgin", 42.0354, -88.2826, 28000, 3.1, "Far-NW"),
    (20, "Hammond IN", 41.5833, -87.5000, 34000, 3.5, "Indiana"),
]


def main():
    conn = duckdb.connect(str(DB_PATH))

    try:
        conn.execute("DELETE FROM gold.store_dim")
        conn.executemany(
            "INSERT INTO gold.store_dim VALUES (?, ?, ?, ?, ?, ?, ?)", STORES
        )

        count = conn.execute("SELECT COUNT(*) FROM gold.store_dim").fetchone()[0]
        print(f"Seeded {count} stores in gold.store_dim")

        # Print summary
        print("\nStore locations:")
        rows = conn.execute(
            "SELECT store_id, name, region FROM gold.store_dim ORDER BY store_id"
        ).fetchall()
        for row in rows:
            print(f"  #{row[0]:2d} {row[1]:<25s} ({row[2]})")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
