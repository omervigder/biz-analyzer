# Multi-Agent BI Platform (v1)

A vertical-slice multi-agent business intelligence platform proving the full pipeline:
DuckDB warehouse → Cube.js semantic layer → LangGraph agent graph → Next.js conversational UI.

## Use Cases

- **Market Basket Analysis** — Apriori/FP-Growth association rules on Instacart transaction data
- **Huff Gravity Site Selection** — optimal store placement using drive-time gravity model
- **Guardrail (negative path)** — undefined metrics are rejected with structured error

## Architecture

```
Next.js (3000) → FastAPI (8000) → LangGraph → Cube.js (4000) + OSRM (5000)
                                       ↓
                              DuckDB (gold schema only)
```

4 agents: Orchestrator (Opus) → Data Engineer (Sonnet) → Data Scientist (Sonnet) → Narrator (Sonnet)

## Prerequisites

- Docker & Docker Compose
- Python 3.12+ with [uv](https://docs.astral.sh/uv/)
- Node.js 22+
- Anthropic API key
- (Optional) Kaggle credentials for Instacart dataset download

## Quick Start

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env with your ANTHROPIC_API_KEY

# 2. Populate the data warehouse (run from host, not in container)
cd api
uv sync --extra scripts
uv run python scripts/init_schema.py
uv run python scripts/ingest_instacart.py
uv run python scripts/ingest_census.py
uv run python scripts/ingest_osm.py
uv run python scripts/seed_stores.py
cd ..

# 3. Start all services
docker compose up --build

# 4. Open the UI
open http://localhost:3000
```

## Example Queries

- "Which products should we co-merchandise with bread?"
- "Where should we open store #21?"
- "Show me churn rate" (triggers guardrail)

## Project Structure

```
├── api/          Python backend (FastAPI + LangGraph agents)
├── web/          Next.js frontend (chat UI + visualizations)
├── cube/         Cube.js semantic layer (DuckDB driver)
├── osrm/         Self-hosted OSRM routing engine
├── data/         DuckDB warehouse file (git-ignored)
├── state/        LangGraph SQLite checkpoints (git-ignored)
├── logs/         Run logs (git-ignored)
└── docs/         Documentation
```

## Running Tests

```bash
cd api
uv run pytest tests/unit/
# Integration tests (requires docker compose up):
uv run pytest tests/integration/
```

## Structural Guardrails

- The `api` container does NOT have the `duckdb` Python driver installed
- The `api` container has NO volume mount to the DuckDB file
- All data access goes through Cube.js REST API (gold schema only)
- Bronze/silver schemas are not modeled in Cube — no handles exist for agents to reach raw data
