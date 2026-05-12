"""Ingest Instacart dataset into DuckDB bronze and gold schemas.

Data source: Instacart Online Grocery Shopping Dataset 2017
https://www.kaggle.com/c/instacart-market-basket-analysis/data

Usage:
    # If you have the CSVs downloaded:
    uv run python scripts/ingest_instacart.py --data-dir /path/to/instacart/csvs

    # Or download a sample for demo purposes:
    uv run python scripts/ingest_instacart.py --sample
"""

import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DB_PATH = DATA_DIR / "warehouse.duckdb"


def generate_sample_data(conn: duckdb.DuckDBPyConnection):
    """Generate synthetic Instacart-like sample data for demo purposes."""
    print("Generating synthetic sample data...")

    # Departments
    departments = [
        (1, "frozen"), (2, "other"), (3, "bakery"), (4, "produce"),
        (5, "alcohol"), (6, "international"), (7, "beverages"),
        (8, "pets"), (9, "dry goods pasta"), (10, "bulk"),
        (11, "personal care"), (12, "meat seafood"), (13, "pantry"),
        (14, "breakfast"), (15, "canned goods"), (16, "dairy eggs"),
        (17, "household"), (18, "babies"), (19, "snacks"), (20, "deli"),
        (21, "missing"),
    ]

    # Aisles (subset)
    aisles = [
        (1, "prepared soups salads"), (2, "specialty cheeses"),
        (3, "energy granola bars"), (4, "instant foods"),
        (5, "marinades meat preparation"), (6, "other"),
        (7, "packaged meat"), (8, "bakery desserts"),
        (9, "pasta sauce"), (10, "kitchen supplies"),
        (11, "cold flu allergy"), (12, "fresh pasta"),
        (13, "prepared meals"), (14, "tofu meat alternatives"),
        (15, "packaged seafood"), (16, "fresh herbs"),
        (17, "buns rolls"), (18, "dog food care"),
        (19, "tea"), (20, "baby bath body care"),
        (21, "frozen juice"), (22, "cereals"),
        (23, "refrigerated"), (24, "bread"),
        (25, "peanut butter jelly"), (26, "milk"),
        (27, "butter"), (28, "eggs"),
        (29, "chips pretzels"), (30, "fresh fruits"),
    ]

    # Products designed for strong market basket associations
    products = [
        # Bread cluster
        (1, "Whole Wheat Bread", 24, 3),
        (2, "White Bread", 24, 3),
        (3, "Multigrain Bread", 24, 3),
        # Peanut butter cluster (frequently bought with bread)
        (4, "Creamy Peanut Butter", 25, 13),
        (5, "Crunchy Peanut Butter", 25, 13),
        (6, "Strawberry Jelly", 25, 13),
        # Milk + cereal cluster
        (7, "Whole Milk", 26, 16),
        (8, "2% Reduced Fat Milk", 26, 16),
        (9, "Honey Nut Cheerios", 22, 14),
        (10, "Frosted Flakes", 22, 14),
        # Produce cluster
        (11, "Banana", 30, 4),
        (12, "Organic Strawberries", 30, 4),
        (13, "Avocado", 30, 4),
        (14, "Baby Spinach", 30, 4),
        # Eggs + butter cluster
        (15, "Large Brown Eggs", 28, 16),
        (16, "Unsalted Butter", 27, 16),
        (17, "Salted Butter", 27, 16),
        # Snacks
        (18, "Tortilla Chips", 29, 19),
        (19, "Salsa", 9, 13),
        (20, "Guacamole", 30, 4),
        # Beverages
        (21, "Orange Juice", 21, 7),
        (22, "Sparkling Water", 21, 7),
        (23, "Coffee Beans", 19, 7),
        # Pasta cluster
        (24, "Spaghetti", 12, 9),
        (25, "Marinara Sauce", 9, 13),
        (26, "Parmesan Cheese", 2, 16),
        # Chips + dip
        (27, "Potato Chips", 29, 19),
        (28, "French Onion Dip", 23, 16),
        # Meat
        (29, "Ground Beef", 7, 12),
        (30, "Chicken Breast", 7, 12),
    ]

    conn.execute("DELETE FROM bronze.instacart_departments")
    conn.execute("DELETE FROM bronze.instacart_aisles")
    conn.execute("DELETE FROM bronze.instacart_products")
    conn.execute("DELETE FROM bronze.instacart_orders")
    conn.execute("DELETE FROM bronze.instacart_order_products")

    conn.executemany(
        "INSERT INTO bronze.instacart_departments VALUES (?, ?)", departments
    )
    conn.executemany("INSERT INTO bronze.instacart_aisles VALUES (?, ?)", aisles)
    conn.executemany(
        "INSERT INTO bronze.instacart_products VALUES (?, ?, ?, ?)", products
    )

    # Generate orders with realistic basket patterns
    rng = np.random.default_rng(42)
    num_users = 5000
    num_orders = 50000

    # Define basket affinity patterns (products that go together)
    affinity_groups = [
        [1, 4, 6],       # bread + peanut butter + jelly
        [2, 5, 6],       # white bread + crunchy PB + jelly
        [7, 9, 11],      # milk + cereal + banana
        [8, 10, 11],     # milk + cereal + banana
        [11, 12, 13],    # banana + strawberries + avocado
        [13, 14, 15],    # avocado + spinach + eggs
        [15, 16, 1],     # eggs + butter + bread
        [18, 19, 20],    # chips + salsa + guacamole
        [24, 25, 26],    # spaghetti + sauce + parmesan
        [27, 28, 22],    # chips + dip + sparkling water
        [29, 25, 26],    # ground beef + sauce + parmesan
        [30, 14, 13],    # chicken + spinach + avocado
        [7, 22, 9],      # milk + cereal alternative
        [1, 16, 15],     # bread + butter + eggs (breakfast)
        [21, 11, 12],    # OJ + banana + strawberries
    ]

    orders = []
    order_products = []
    order_id = 1

    for _ in range(num_orders):
        user_id = rng.integers(1, num_users + 1)
        order_dow = rng.integers(0, 7)
        order_hour = rng.integers(6, 22)
        order_number = rng.integers(1, 50)
        days_since = float(rng.integers(1, 30)) if order_number > 1 else None

        orders.append((order_id, user_id, "prior", order_number, order_dow, order_hour, days_since))

        # Pick 1-3 affinity groups for this basket
        num_groups = rng.integers(1, 4)
        chosen_groups = rng.choice(len(affinity_groups), size=num_groups, replace=False)

        basket_products = set()
        for g_idx in chosen_groups:
            group = affinity_groups[g_idx]
            # Include all or subset of group with high probability
            for pid in group:
                if rng.random() < 0.75:
                    basket_products.add(pid)

        # Add some random products
        num_random = rng.integers(0, 4)
        random_pids = rng.integers(1, 31, size=num_random)
        basket_products.update(random_pids.tolist())

        for add_order, pid in enumerate(sorted(basket_products), 1):
            reordered = 1 if rng.random() < 0.4 else 0
            order_products.append((order_id, int(pid), add_order, reordered))

        order_id += 1

    # Bulk insert
    conn.executemany(
        "INSERT INTO bronze.instacart_orders VALUES (?, ?, ?, ?, ?, ?, ?)", orders
    )
    conn.executemany(
        "INSERT INTO bronze.instacart_order_products VALUES (?, ?, ?, ?)",
        order_products,
    )

    print(f"  Generated {len(orders)} orders with {len(order_products)} line items")


def ingest_from_csvs(conn: duckdb.DuckDBPyConnection, data_dir: Path):
    """Ingest real Instacart CSVs from a local directory."""
    print(f"Ingesting from {data_dir}...")

    csv_files = {
        "orders": "orders.csv",
        "products": "products.csv",
        "order_products__prior": "order_products__prior.csv",
        "departments": "departments.csv",
        "aisles": "aisles.csv",
    }

    for name, filename in csv_files.items():
        filepath = data_dir / filename
        if not filepath.exists():
            print(f"  WARNING: {filepath} not found, skipping")
            continue

        if name == "orders":
            conn.execute(f"""
                INSERT INTO bronze.instacart_orders
                SELECT * FROM read_csv_auto('{filepath}')
            """)
        elif name == "products":
            conn.execute(f"""
                INSERT INTO bronze.instacart_products
                SELECT * FROM read_csv_auto('{filepath}')
            """)
        elif name == "order_products__prior":
            conn.execute(f"""
                INSERT INTO bronze.instacart_order_products
                SELECT * FROM read_csv_auto('{filepath}')
            """)
        elif name == "departments":
            conn.execute(f"""
                INSERT INTO bronze.instacart_departments
                SELECT * FROM read_csv_auto('{filepath}')
            """)
        elif name == "aisles":
            conn.execute(f"""
                INSERT INTO bronze.instacart_aisles
                SELECT * FROM read_csv_auto('{filepath}')
            """)

        count = conn.execute(f"SELECT COUNT(*) FROM bronze.instacart_{name.split('__')[0] if '__' in name else name}").fetchone()[0]
        print(f"  {name}: {count} rows")


def build_gold_layer(conn: duckdb.DuckDBPyConnection):
    """Transform bronze → gold.basket_facts and gold.product_dim."""
    print("Building gold layer...")

    conn.execute("DELETE FROM gold.basket_facts")
    conn.execute("""
        INSERT INTO gold.basket_facts
        SELECT
            o.order_id,
            o.user_id,
            op.product_id,
            p.product_name,
            COALESCE(d.department, 'unknown'),
            COALESCE(a.aisle, 'unknown'),
            o.order_dow,
            o.order_hour_of_day,
            op.reordered
        FROM bronze.instacart_orders o
        JOIN bronze.instacart_order_products op ON o.order_id = op.order_id
        JOIN bronze.instacart_products p ON op.product_id = p.product_id
        LEFT JOIN bronze.instacart_departments d ON p.department_id = d.department_id
        LEFT JOIN bronze.instacart_aisles a ON p.aisle_id = a.aisle_id
    """)

    conn.execute("DELETE FROM gold.product_dim")
    conn.execute("""
        INSERT INTO gold.product_dim
        SELECT DISTINCT
            p.product_id,
            p.product_name,
            COALESCE(d.department, 'unknown'),
            COALESCE(a.aisle, 'unknown')
        FROM bronze.instacart_products p
        LEFT JOIN bronze.instacart_departments d ON p.department_id = d.department_id
        LEFT JOIN bronze.instacart_aisles a ON p.aisle_id = a.aisle_id
    """)

    basket_count = conn.execute("SELECT COUNT(*) FROM gold.basket_facts").fetchone()[0]
    product_count = conn.execute("SELECT COUNT(*) FROM gold.product_dim").fetchone()[0]
    print(f"  gold.basket_facts: {basket_count} rows")
    print(f"  gold.product_dim: {product_count} rows")


def main():
    parser = argparse.ArgumentParser(description="Ingest Instacart data into DuckDB")
    parser.add_argument("--data-dir", type=Path, help="Path to directory with Instacart CSVs")
    parser.add_argument("--sample", action="store_true", help="Generate synthetic sample data")
    args = parser.parse_args()

    if not args.data_dir and not args.sample:
        print("No --data-dir specified, defaulting to --sample mode")
        args.sample = True

    conn = duckdb.connect(str(DB_PATH))

    try:
        if args.sample:
            generate_sample_data(conn)
        else:
            ingest_from_csvs(conn, args.data_dir)

        build_gold_layer(conn)
        print("\nInstacart ingestion complete.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
