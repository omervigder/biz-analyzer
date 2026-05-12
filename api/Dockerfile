FROM python:3.12-slim

# Install uv for fast dependency resolution
RUN pip install --no-cache-dir uv

WORKDIR /app

# Copy dependency manifest
COPY pyproject.toml ./

# Install WITHOUT [scripts] extras — this ensures duckdb is NEVER in this container
RUN uv pip install --system --no-cache .

# Copy application source
COPY src/ src/

# Create state and logs directories
RUN mkdir -p /app/state /app/logs

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --retries=5 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health').raise_for_status()"

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
