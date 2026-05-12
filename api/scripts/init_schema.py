"""Initialize DuckDB warehouse with bronze/silver/gold schemas and table DDL."""

import duckdb
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DB_PATH = DATA_DIR / "warehouse.duckdb"


def init_database():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(DB_PATH))

    # Create schemas
    conn.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    conn.execute("CREATE SCHEMA IF NOT EXISTS silver")
    conn.execute("CREATE SCHEMA IF NOT EXISTS gold")

    # Bronze tables - raw ingested data
    conn.execute("""
        CREATE TABLE IF NOT EXISTS bronze.instacart_orders (
            order_id INTEGER,
            user_id INTEGER,
            eval_set VARCHAR,
            order_number INTEGER,
            order_dow INTEGER,
            order_hour_of_day INTEGER,
            days_since_prior_order DOUBLE
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS bronze.instacart_products (
            product_id INTEGER,
            product_name VARCHAR,
            aisle_id INTEGER,
            department_id INTEGER
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS bronze.instacart_order_products (
            order_id INTEGER,
            product_id INTEGER,
            add_to_cart_order INTEGER,
            reordered INTEGER
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS bronze.instacart_departments (
            department_id INTEGER,
            department VARCHAR
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS bronze.instacart_aisles (
            aisle_id INTEGER,
            aisle VARCHAR
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS bronze.census_tracts (
            geoid VARCHAR,
            state_fips VARCHAR,
            county_fips VARCHAR,
            tract_fips VARCHAR,
            population INTEGER,
            median_income INTEGER,
            land_area_sqkm DOUBLE,
            centroid_lat DOUBLE,
            centroid_lon DOUBLE
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS bronze.osm_pois (
            osm_id BIGINT,
            name VARCHAR,
            lat DOUBLE,
            lon DOUBLE,
            category VARCHAR,
            brand VARCHAR
        )
    """)

    # Gold tables - modeled, Cube-ready
    conn.execute("""
        CREATE TABLE IF NOT EXISTS gold.basket_facts (
            order_id INTEGER,
            user_id INTEGER,
            product_id INTEGER,
            product_name VARCHAR,
            department VARCHAR,
            aisle VARCHAR,
            order_dow INTEGER,
            order_hour_of_day INTEGER,
            reordered INTEGER
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS gold.store_dim (
            store_id INTEGER PRIMARY KEY,
            name VARCHAR,
            lat DOUBLE,
            lon DOUBLE,
            floor_area_sqft INTEGER,
            attraction_weight DOUBLE,
            region VARCHAR
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS gold.product_dim (
            product_id INTEGER PRIMARY KEY,
            product_name VARCHAR,
            department VARCHAR,
            aisle VARCHAR
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS gold.demand_grid (
            geoid VARCHAR PRIMARY KEY,
            state_fips VARCHAR,
            county_fips VARCHAR,
            tract_fips VARCHAR,
            population INTEGER,
            median_income INTEGER,
            land_area_sqkm DOUBLE,
            centroid_lat DOUBLE,
            centroid_lon DOUBLE
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS gold.competitors (
            osm_id BIGINT PRIMARY KEY,
            name VARCHAR,
            lat DOUBLE,
            lon DOUBLE,
            category VARCHAR,
            brand VARCHAR
        )
    """)

    # Silver views - cleaned intermediaries
    conn.execute("""
        CREATE OR REPLACE VIEW silver.transactions AS
        SELECT
            o.order_id,
            o.user_id,
            op.product_id,
            p.product_name,
            d.department,
            a.aisle,
            o.order_dow,
            o.order_hour_of_day,
            op.reordered
        FROM bronze.instacart_orders o
        JOIN bronze.instacart_order_products op ON o.order_id = op.order_id
        JOIN bronze.instacart_products p ON op.product_id = p.product_id
        LEFT JOIN bronze.instacart_departments d ON p.department_id = d.department_id
        LEFT JOIN bronze.instacart_aisles a ON p.aisle_id = a.aisle_id
    """)

    conn.close()
    print(f"Database initialized at {DB_PATH}")
    print("Schemas: bronze, silver, gold")
    print("Tables created successfully.")


if __name__ == "__main__":
    init_database()
