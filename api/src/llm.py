"""LLM provider abstraction — supports Anthropic Claude and Google Gemini.

Usage:
    from .llm import get_llm

    llm = get_llm("orchestrator")  # Uses orchestrator_model setting
    llm = get_llm("specialist")    # Uses specialist_model setting
    llm = get_llm("orchestrator", temperature=0.3, max_tokens=2048)
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from .settings import settings

logger = logging.getLogger(__name__)


def get_llm(
    role: str = "specialist",
    temperature: float = 0.0,
    max_tokens: int = 4096,
    **kwargs: Any,
) -> BaseChatModel:
    """Get the appropriate LLM client based on provider settings.

    Includes automatic retry with exponential backoff for rate-limit errors.

    Args:
        role: "orchestrator" (most capable) or "specialist" (fast/cheap)
        temperature: Sampling temperature
        max_tokens: Max output tokens
        **kwargs: Additional provider-specific kwargs

    Returns:
        A LangChain chat model instance (Anthropic or Google Gemini) with retry
    """
    provider = settings.llm_provider.lower()

    if role == "orchestrator":
        model = settings.orchestrator_model
    else:
        model = settings.specialist_model

    if provider == "gemini" or provider == "google":
        llm = _get_gemini(model, temperature, max_tokens, **kwargs)
    elif provider == "anthropic":
        llm = _get_anthropic(model, temperature, max_tokens, **kwargs)
    else:
        # Auto-detect from available keys
        if settings.google_api_key:
            llm = _get_gemini(model, temperature, max_tokens, **kwargs)
        elif settings.anthropic_api_key:
            llm = _get_anthropic(model, temperature, max_tokens, **kwargs)
        else:
            raise ValueError(
                "No LLM API key configured. Set GOOGLE_API_KEY (for Gemini) "
                "or ANTHROPIC_API_KEY (for Claude) in your .env file."
            )

    # Wrap with retry for rate-limit resilience
    return llm.with_retry(
        retry_if_exception_type=(Exception,),
        stop_after_attempt=3,
        wait_exponential_jitter=True,
    )


def _get_gemini(
    model: str, temperature: float, max_tokens: int, **kwargs: Any
) -> BaseChatModel:
    """Create a Google Gemini LLM client."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = settings.google_api_key
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is required for Gemini provider")

    logger.debug(f"Creating Gemini LLM: model={model}, temp={temperature}")

    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        max_output_tokens=max_tokens,
        **kwargs,
    )


def _get_anthropic(
    model: str, temperature: float, max_tokens: int, **kwargs: Any
) -> BaseChatModel:
    """Create an Anthropic Claude LLM client."""
    from langchain_anthropic import ChatAnthropic

    api_key = settings.anthropic_api_key
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is required for Anthropic provider")

    logger.debug(f"Creating Anthropic LLM: model={model}, temp={temperature}")

    return ChatAnthropic(
        model=model,
        api_key=api_key,
        max_tokens=max_tokens,
        temperature=temperature,
        **kwargs,
    )
