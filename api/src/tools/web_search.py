"""Web search tool — search engine abstraction for the Deep Research agent.

Supports multiple backends:
- SerpAPI (Google Search)
- Brave Search API
- DuckDuckGo (no API key needed, fallback)
- Google Custom Search API

Returns structured search results with titles, URLs, snippets.
"""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote_plus

import httpx

from ..settings import settings

logger = logging.getLogger(__name__)


async def web_search(
    query: str,
    num_results: int = 10,
    search_type: str = "general",
    time_range: str | None = None,
    site_filter: str | None = None,
) -> dict[str, Any]:
    """Execute a web search and return structured results.

    Args:
        query: Search query string
        num_results: Number of results to return (max 20)
        search_type: "general", "news", "academic", "social"
        time_range: Time filter — "day", "week", "month", "year", None (all time)
        site_filter: Restrict to a specific domain (e.g., "reddit.com")

    Returns:
        dict with:
            - query: The search query used
            - results: List of {title, url, snippet, source, date}
            - metadata: Search metadata
    """
    # Build effective query
    effective_query = query
    if site_filter:
        effective_query = f"site:{site_filter} {query}"
    if search_type == "news":
        effective_query = f"{effective_query} news"
    elif search_type == "academic":
        effective_query = f"{effective_query} research paper study"

    logger.info(f"Web search: '{effective_query}' (type={search_type}, range={time_range})")

    # Try backends in order of preference
    serp_api_key = getattr(settings, "serp_api_key", "")
    brave_api_key = getattr(settings, "brave_search_api_key", "")

    results = None

    if serp_api_key:
        results = await _search_serpapi(effective_query, num_results, time_range, serp_api_key)

    if not results and brave_api_key:
        results = await _search_brave(effective_query, num_results, time_range, brave_api_key)

    if not results:
        results = await _search_duckduckgo(effective_query, num_results)

    return {
        "query": query,
        "effective_query": effective_query,
        "results": results or [],
        "result_count": len(results) if results else 0,
        "metadata": {
            "search_type": search_type,
            "time_range": time_range,
            "site_filter": site_filter,
            "backend": "serpapi" if serp_api_key else ("brave" if brave_api_key else "duckduckgo"),
        },
    }


async def search_multiple(
    queries: list[str],
    num_results_per_query: int = 5,
    search_type: str = "general",
) -> list[dict[str, Any]]:
    """Execute multiple searches in parallel.

    Args:
        queries: List of search queries
        num_results_per_query: Results per query
        search_type: Search type for all queries

    Returns:
        List of search result dicts
    """
    import asyncio

    semaphore = asyncio.Semaphore(3)  # Limit concurrent searches

    async def _limited_search(q: str) -> dict[str, Any]:
        async with semaphore:
            return await web_search(q, num_results_per_query, search_type)

    tasks = [_limited_search(q) for q in queries[:10]]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    return [
        r if isinstance(r, dict) else {"query": queries[i], "results": [], "metadata": {"error": str(r)}}
        for i, r in enumerate(results)
    ]


# ─── Backend implementations ────────────────────────────────────────────────────

async def _search_serpapi(
    query: str, num_results: int, time_range: str | None, api_key: str
) -> list[dict[str, Any]] | None:
    """Search using SerpAPI (Google Search)."""
    try:
        params: dict[str, Any] = {
            "q": query,
            "api_key": api_key,
            "engine": "google",
            "num": min(num_results, 20),
        }

        if time_range:
            time_map = {"day": "d", "week": "w", "month": "m", "year": "y"}
            if time_range in time_map:
                params["tbs"] = f"qdr:{time_map[time_range]}"

        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get("https://serpapi.com/search", params=params)
            response.raise_for_status()

        data = response.json()
        results = []

        for item in data.get("organic_results", [])[:num_results]:
            results.append({
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
                "source": item.get("displayed_link", ""),
                "date": item.get("date", ""),
                "position": item.get("position", 0),
            })

        # Also include news results if available
        for item in data.get("news_results", [])[:5]:
            results.append({
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
                "source": item.get("source", {}).get("name", ""),
                "date": item.get("date", ""),
                "type": "news",
            })

        return results if results else None

    except Exception as e:
        logger.warning(f"SerpAPI search failed: {e}")
        return None


async def _search_brave(
    query: str, num_results: int, time_range: str | None, api_key: str
) -> list[dict[str, Any]] | None:
    """Search using Brave Search API."""
    try:
        params: dict[str, Any] = {
            "q": query,
            "count": min(num_results, 20),
        }

        if time_range:
            time_map = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}
            if time_range in time_map:
                params["freshness"] = time_map[time_range]

        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": api_key,
        }

        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                params=params,
                headers=headers,
            )
            response.raise_for_status()

        data = response.json()
        results = []

        for item in data.get("web", {}).get("results", [])[:num_results]:
            results.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "snippet": item.get("description", ""),
                "source": item.get("meta_url", {}).get("hostname", ""),
                "date": item.get("age", ""),
            })

        return results if results else None

    except Exception as e:
        logger.warning(f"Brave search failed: {e}")
        return None


async def _search_duckduckgo(query: str, num_results: int) -> list[dict[str, Any]] | None:
    """Search using DuckDuckGo HTML (no API key needed).

    Uses the DuckDuckGo lite/html interface for basic results.
    """
    try:
        url = "https://html.duckduckgo.com/html/"
        data = {"q": query, "b": ""}

        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            response = await client.post(url, data=data)
            response.raise_for_status()

        # Parse results from HTML
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(response.text, "html.parser")

        results = []
        for result_div in soup.find_all("div", class_="result")[:num_results]:
            title_el = result_div.find("a", class_="result__a")
            snippet_el = result_div.find("a", class_="result__snippet")

            if title_el:
                title = title_el.get_text(strip=True)
                link = title_el.get("href", "")

                # DuckDuckGo wraps URLs in a redirect — extract actual URL
                if "uddg=" in link:
                    from urllib.parse import unquote, parse_qs, urlparse
                    parsed = urlparse(link)
                    qs = parse_qs(parsed.query)
                    link = unquote(qs.get("uddg", [link])[0])

                snippet = snippet_el.get_text(strip=True) if snippet_el else ""

                results.append({
                    "title": title,
                    "url": link,
                    "snippet": snippet,
                    "source": urlparse(link).netloc if link.startswith("http") else "",
                    "date": "",
                })

        return results if results else None

    except Exception as e:
        logger.warning(f"DuckDuckGo search failed: {e}")
        return None


def extract_domain(url: str) -> str:
    """Extract clean domain from URL."""
    from urllib.parse import urlparse
    try:
        parsed = urlparse(url)
        domain = parsed.netloc
        if domain.startswith("www."):
            domain = domain[4:]
        return domain
    except Exception:
        return ""
