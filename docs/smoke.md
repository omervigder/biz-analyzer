# Smoke Test Checklist

## Data Layer
- [ ] `uv run python scripts/init_schema.py` — creates bronze/silver/gold schemas
- [ ] `uv run python scripts/ingest_instacart.py` — populates gold.basket_facts
- [ ] `uv run python scripts/ingest_census.py` — populates gold.geo_tracts
- [ ] `uv run python scripts/ingest_osm.py` — populates gold.competitors
- [ ] `uv run python scripts/seed_stores.py` — populates gold.store_anchors
- [ ] Verify: `duckdb data/warehouse.duckdb "SELECT COUNT(*) FROM gold.basket_facts"` > 0

## Cube.js
- [ ] `docker compose up cube` — container starts healthy
- [ ] `curl http://localhost:4000/cubejs-api/v1/meta` returns cube metadata
- [ ] All 5 cubes present: transactions, stores, products, demand_grid, competitors

## OSRM
- [ ] `docker compose up osrm` — container starts healthy
- [ ] `curl "http://localhost:5000/route/v1/driving/-87.65,41.85;-87.63,41.87"` returns valid route

## API
- [ ] `docker compose up api` — container starts healthy
- [ ] `curl http://localhost:8000/health` → `{"status": "ok"}`
- [ ] POST /api/chat with market basket query → returns session_id
- [ ] GET /api/stream/{session_id} → receives SSE events

## Frontend
- [ ] `docker compose up web` — container starts healthy
- [ ] Open http://localhost:3000 — chat shell renders
- [ ] Type "what goes well with bread?" → insight cards + bar chart
- [ ] Type "where should we open store #21?" → D3 choropleth map
- [ ] Type "show me churn rate" → red guardrail card
- [ ] Hover XAI tooltip → model/confidence/provenance shown
- [ ] Click action button → toast notification appears

## End-to-End
- [ ] `docker compose up` — all 4 containers healthy from scratch
- [ ] All three acceptance scenarios produce correct responses
- [ ] Progressive streaming indicators animate (Planning → Fetching → Analyzing → Done)
- [ ] Run logs appear in ./logs/run-{trace_id}.jsonl
