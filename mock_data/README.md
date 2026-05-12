# Mock Data

Pre-generated static data files for local development and testing.
No external API calls or downloads needed.

## Usage

```bash
cd api
uv sync --extra scripts
uv run python scripts/load_mock_data.py
```

This populates `data/warehouse.duckdb` with all gold-layer tables from the JSON files here.

## Files

| File | Table | Rows | Description |
|------|-------|------|-------------|
| orders.json | gold.basket_facts | 5000 baskets | Synthetic Instacart-style transactions |
| products.json | gold.product_dim | 30 | Product catalog |
| stores.json | gold.store_dim | 20 | Chicago metro store locations |
| demand_grid.json | gold.demand_grid | 150 | Census tract demographics |
| competitors.json | gold.competitors | 40 | Competitor retail POIs |
