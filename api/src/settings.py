"""Application settings loaded from environment variables."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM Provider: "gemini" or "anthropic" (auto-detects from available keys if empty)
    llm_provider: str = "gemini"

    # API Keys (set the one matching your provider)
    google_api_key: str = ""  # For Gemini
    anthropic_api_key: str = ""  # For Claude

    # Model names — defaults are Gemini; override for Anthropic
    # Gemini models: gemini-2.5-pro, gemini-2.5-flash, gemini-2.0-flash
    # Anthropic models: claude-opus-4-6-20250514, claude-sonnet-4-6-20250514
    orchestrator_model: str = "gemini-2.5-flash"
    specialist_model: str = "gemini-2.5-flash"

    # Cube.js
    cube_api_url: str = "http://cube:4000"
    cubejs_api_secret: str = "local-dev-secret"

    # OSRM
    osrm_base_url: str = "http://osrm:5000"

    # External APIs (optional — enhances Deep Research agent)
    news_api_key: str = ""  # NewsAPI.org key for enhanced news fetching
    serp_api_key: str = ""  # SerpAPI key for Google Search results
    brave_search_api_key: str = ""  # Brave Search API key (free tier available)

    # State & Logging
    langgraph_state_path: str = "/app/state/checkpoints.sqlite"
    log_path: str = "/app/logs"

    # API
    api_port: int = 8000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
