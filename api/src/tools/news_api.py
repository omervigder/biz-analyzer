"""News and events API tool — fetches current news, trends, and event data.

Supports:
- News article search (via NewsAPI, GNews, or RSS)
- Google Trends proxy
- Local event discovery
- Financial/market news
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Any
from xml.etree import ElementTree

import httpx

from ..settings import settings

logger = logging.getLogger(__name__)


async def fetch_news(
    query: str,
    category: str = "business",
    days_back: int = 7,
    max_results: int = 20,
    language: str = "en",
) -> dict[str, Any]:
    """Fetch recent news articles matching a query.

    Uses GNews RSS as primary source (no API key needed).
    Falls back to parsing Google News RSS.

    Args:
        query: Search query (e.g., "raw material shortage semiconductor")
        category: News category ("business", "technology", "world", "science")
        days_back: How many days back to search
        max_results: Maximum number of articles to return
        language: Language code

    Returns:
        dict with articles list and metadata
    """
    logger.info(f"Fetching news: query='{query}', category={category}, days={days_back}")

    articles = []

    # Try Google News RSS (no API key needed)
    try:
        google_articles = await _fetch_google_news_rss(query, language, max_results)
        articles.extend(google_articles)
    except Exception as e:
        logger.warning(f"Google News RSS failed: {e}")

    # If we have a NewsAPI key, also try that
    news_api_key = getattr(settings, "news_api_key", "")
    if news_api_key and len(articles) < max_results:
        try:
            api_articles = await _fetch_newsapi(query, category, days_back, max_results, news_api_key)
            articles.extend(api_articles)
        except Exception as e:
            logger.warning(f"NewsAPI failed: {e}")

    # Deduplicate by title similarity
    articles = _deduplicate_articles(articles)[:max_results]

    return {
        "query": query,
        "category": category,
        "article_count": len(articles),
        "articles": articles,
        "metadata": {
            "days_back": days_back,
            "language": language,
            "sources_used": ["google_news_rss"] + (["newsapi"] if news_api_key else []),
        },
    }


async def fetch_trends(
    keywords: list[str],
    timeframe: str = "today 3-m",
    geo: str = "US",
) -> dict[str, Any]:
    """Fetch search trend data for keywords.

    Uses Google Trends RSS/suggestions endpoint as a proxy.

    Args:
        keywords: List of keywords to track (max 5)
        timeframe: Time range ("today 1-m", "today 3-m", "today 12-m")
        geo: Geographic region code

    Returns:
        dict with trend data per keyword
    """
    logger.info(f"Fetching trends: keywords={keywords}, geo={geo}")

    trends = []
    for keyword in keywords[:5]:
        try:
            # Use Google Trends suggestions API (lightweight, no auth)
            suggestions = await _fetch_trend_suggestions(keyword)
            trends.append({
                "keyword": keyword,
                "suggestions": suggestions,
                "related_queries": [],
            })
        except Exception as e:
            logger.warning(f"Trend fetch failed for '{keyword}': {e}")
            trends.append({"keyword": keyword, "suggestions": [], "error": str(e)})

    return {
        "keywords": keywords,
        "geo": geo,
        "timeframe": timeframe,
        "trends": trends,
        "metadata": {"source": "google_trends_suggestions"},
    }


async def fetch_events(
    location: str,
    radius_km: int = 25,
    days_ahead: int = 14,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch local events near a location.

    Uses free event listing sources and RSS feeds.

    Args:
        location: City or address string
        radius_km: Search radius in km
        days_ahead: How many days ahead to look
        categories: Event categories to filter by

    Returns:
        dict with events list
    """
    logger.info(f"Fetching events: location={location}, radius={radius_km}km")

    # This is a placeholder for event API integration
    # In production, would use Eventbrite API, Meetup API, or local event scrapers
    return {
        "location": location,
        "radius_km": radius_km,
        "days_ahead": days_ahead,
        "events": [],
        "event_count": 0,
        "metadata": {
            "source": "event_api_placeholder",
            "note": "Connect to Eventbrite/Meetup API for real data",
        },
    }


async def fetch_financial_news(
    symbols: list[str] | None = None,
    topics: list[str] | None = None,
    max_results: int = 15,
) -> dict[str, Any]:
    """Fetch financial/market news.

    Args:
        symbols: Stock/commodity symbols (e.g., ["AAPL", "CRUDE_OIL"])
        topics: Financial topics (e.g., ["inflation", "supply chain"])
        max_results: Maximum results

    Returns:
        dict with financial articles
    """
    query_parts = []
    if symbols:
        query_parts.extend(symbols[:3])
    if topics:
        query_parts.extend(topics[:3])

    query = " OR ".join(query_parts) if query_parts else "market economy business"

    # Reuse the general news fetcher with financial focus
    result = await fetch_news(
        query=query,
        category="business",
        days_back=3,
        max_results=max_results,
    )

    result["symbols"] = symbols or []
    result["topics"] = topics or []
    return result


# ─── Private helpers ─────────────────────────────────────────────────────────────

async def _fetch_google_news_rss(
    query: str, language: str, max_results: int
) -> list[dict[str, Any]]:
    """Fetch from Google News RSS feed."""
    encoded_query = query.replace(" ", "+")
    url = f"https://news.google.com/rss/search?q={encoded_query}&hl={language}&gl=US&ceid=US:en"

    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.get(url)
        response.raise_for_status()

    articles = []
    root = ElementTree.fromstring(response.text)

    for item in root.findall(".//item")[:max_results]:
        title = item.findtext("title", "")
        link = item.findtext("link", "")
        pub_date = item.findtext("pubDate", "")
        source = item.findtext("source", "")

        # Clean up title (remove source suffix)
        if " - " in title:
            title_parts = title.rsplit(" - ", 1)
            title = title_parts[0]
            if not source:
                source = title_parts[1] if len(title_parts) > 1 else ""

        articles.append({
            "title": title,
            "url": link,
            "published": pub_date,
            "source": source,
            "summary": "",  # RSS doesn't include summaries
        })

    return articles


async def _fetch_newsapi(
    query: str, category: str, days_back: int, max_results: int, api_key: str
) -> list[dict[str, Any]]:
    """Fetch from NewsAPI.org."""
    from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "from": from_date,
        "sortBy": "relevancy",
        "pageSize": min(max_results, 100),
        "apiKey": api_key,
        "language": "en",
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.get(url, params=params)
        response.raise_for_status()

    data = response.json()
    articles = []

    for article in data.get("articles", []):
        articles.append({
            "title": article.get("title", ""),
            "url": article.get("url", ""),
            "published": article.get("publishedAt", ""),
            "source": article.get("source", {}).get("name", ""),
            "summary": article.get("description", ""),
            "author": article.get("author", ""),
        })

    return articles


async def _fetch_trend_suggestions(keyword: str) -> list[dict[str, str]]:
    """Fetch Google Trends autocomplete suggestions for a keyword."""
    url = f"https://trends.google.com/trends/api/autocomplete/{keyword}"
    params = {"hl": "en-US"}

    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(url, params=params)

    # Google returns JSONP-like response with ")]}'" prefix
    text = response.text
    if text.startswith(")]}'"):
        text = text[5:]

    import json
    try:
        data = json.loads(text)
        topics = data.get("default", {}).get("topics", [])
        return [
            {"title": t.get("title", ""), "type": t.get("type", "")}
            for t in topics[:10]
        ]
    except (json.JSONDecodeError, KeyError):
        return []


def _deduplicate_articles(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove near-duplicate articles based on title similarity."""
    seen_titles: set[str] = set()
    unique = []

    for article in articles:
        title = article.get("title", "").lower().strip()
        # Simple dedup: normalize and check first 50 chars
        normalized = re.sub(r"[^a-z0-9 ]", "", title)[:50]
        if normalized and normalized not in seen_titles:
            seen_titles.add(normalized)
            unique.append(article)

    return unique
