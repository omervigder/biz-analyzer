"""Web scraping tool — async content extraction from public web pages.

Supports:
- Competitor price monitoring
- Review extraction (Amazon, Google, social media)
- Job posting analysis
- News article extraction
- Generic structured content extraction
"""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup, Tag

logger = logging.getLogger(__name__)

# Default headers to mimic a standard browser
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


async def web_scrape(
    url: str,
    extraction_mode: str = "auto",
    selectors: dict[str, str] | None = None,
    max_items: int = 50,
) -> dict[str, Any]:
    """Scrape and extract structured data from a web page.

    Args:
        url: Target URL to scrape
        extraction_mode: One of "auto", "prices", "reviews", "jobs", "articles", "raw"
        selectors: Optional CSS selectors for custom extraction
        max_items: Maximum number of items to extract

    Returns:
        dict with:
            - url: The scraped URL
            - title: Page title
            - items: List of extracted structured items
            - raw_text: Cleaned text content (truncated)
            - metadata: Extraction metadata
    """
    logger.info(f"Scraping: {url} (mode={extraction_mode})")

    try:
        async with httpx.AsyncClient(
            timeout=30.0,
            headers=DEFAULT_HEADERS,
            follow_redirects=True,
        ) as client:
            response = await client.get(url)
            response.raise_for_status()

        html = response.text
        soup = BeautifulSoup(html, "html.parser")

        # Remove script and style elements
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()

        title = soup.title.string.strip() if soup.title and soup.title.string else ""

        # Route to appropriate extractor
        if extraction_mode == "prices":
            items = _extract_prices(soup, max_items)
        elif extraction_mode == "reviews":
            items = _extract_reviews(soup, max_items)
        elif extraction_mode == "jobs":
            items = _extract_job_postings(soup, max_items)
        elif extraction_mode == "articles":
            items = _extract_articles(soup, max_items)
        elif extraction_mode == "raw" or selectors:
            items = _extract_custom(soup, selectors or {}, max_items)
        else:
            # Auto-detect based on page content
            items = _auto_extract(soup, url, max_items)

        # Get clean text (limited to prevent context bloat)
        raw_text = soup.get_text(separator="\n", strip=True)
        raw_text = re.sub(r"\n{3,}", "\n\n", raw_text)[:5000]

        return {
            "url": url,
            "title": title,
            "items": items,
            "item_count": len(items),
            "raw_text": raw_text,
            "metadata": {
                "extraction_mode": extraction_mode,
                "status_code": response.status_code,
                "content_length": len(html),
                "domain": urlparse(url).netloc,
            },
        }

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error scraping {url}: {e.response.status_code}")
        return {
            "url": url,
            "title": "",
            "items": [],
            "item_count": 0,
            "raw_text": "",
            "metadata": {"error": f"HTTP {e.response.status_code}", "extraction_mode": extraction_mode},
        }
    except Exception as e:
        logger.error(f"Scraping failed for {url}: {e}")
        return {
            "url": url,
            "title": "",
            "items": [],
            "item_count": 0,
            "raw_text": "",
            "metadata": {"error": str(e), "extraction_mode": extraction_mode},
        }


async def multi_scrape(
    urls: list[str],
    extraction_mode: str = "auto",
    max_items_per_page: int = 20,
) -> list[dict[str, Any]]:
    """Scrape multiple URLs concurrently.

    Args:
        urls: List of URLs to scrape
        extraction_mode: Extraction mode to apply to all pages
        max_items_per_page: Max items per page

    Returns:
        List of scrape results (same format as web_scrape)
    """
    import asyncio

    # Limit concurrent requests to avoid rate limiting
    semaphore = asyncio.Semaphore(5)

    async def _limited_scrape(url: str) -> dict[str, Any]:
        async with semaphore:
            return await web_scrape(url, extraction_mode, max_items=max_items_per_page)

    tasks = [_limited_scrape(url) for url in urls[:20]]  # Max 20 URLs
    results = await asyncio.gather(*tasks, return_exceptions=True)

    return [
        r if isinstance(r, dict) else {"url": urls[i], "items": [], "metadata": {"error": str(r)}}
        for i, r in enumerate(results)
    ]


def _extract_prices(soup: BeautifulSoup, max_items: int) -> list[dict[str, Any]]:
    """Extract product prices from e-commerce pages."""
    items = []

    # Common price patterns
    price_pattern = re.compile(r"\$[\d,]+\.?\d*|€[\d,]+\.?\d*|£[\d,]+\.?\d*|[\d,]+\.?\d*\s*(?:USD|EUR|GBP|ILS)")

    # Look for product containers
    product_containers = soup.find_all(
        ["div", "li", "article"],
        class_=re.compile(r"product|item|card|listing", re.I),
    )

    for container in product_containers[:max_items]:
        item: dict[str, Any] = {}

        # Product name
        name_el = container.find(["h2", "h3", "h4", "a", "span"], class_=re.compile(r"name|title|product", re.I))
        if name_el:
            item["name"] = name_el.get_text(strip=True)

        # Price
        price_el = container.find(class_=re.compile(r"price|cost|amount", re.I))
        if price_el:
            price_text = price_el.get_text(strip=True)
            match = price_pattern.search(price_text)
            if match:
                item["price"] = match.group()
                item["price_raw"] = price_text

        # Rating
        rating_el = container.find(class_=re.compile(r"rating|stars|review", re.I))
        if rating_el:
            item["rating"] = rating_el.get_text(strip=True)

        # URL
        link = container.find("a", href=True)
        if link:
            item["url"] = link["href"]

        if item.get("name") or item.get("price"):
            items.append(item)

    return items


def _extract_reviews(soup: BeautifulSoup, max_items: int) -> list[dict[str, Any]]:
    """Extract product/service reviews."""
    items = []

    review_containers = soup.find_all(
        ["div", "article", "section"],
        class_=re.compile(r"review|comment|feedback|testimonial", re.I),
    )

    for container in review_containers[:max_items]:
        item: dict[str, Any] = {}

        # Review text
        text_el = container.find(class_=re.compile(r"text|body|content|description", re.I))
        if text_el:
            item["text"] = text_el.get_text(strip=True)[:500]
        else:
            # Fallback: get all paragraph text
            paragraphs = container.find_all("p")
            if paragraphs:
                item["text"] = " ".join(p.get_text(strip=True) for p in paragraphs)[:500]

        # Rating/stars
        rating_el = container.find(class_=re.compile(r"rating|star|score", re.I))
        if rating_el:
            item["rating"] = rating_el.get_text(strip=True)
            # Try to extract numeric rating from aria-label or title
            if rating_el.get("aria-label"):
                item["rating_text"] = rating_el["aria-label"]

        # Author
        author_el = container.find(class_=re.compile(r"author|user|name|reviewer", re.I))
        if author_el:
            item["author"] = author_el.get_text(strip=True)

        # Date
        date_el = container.find(class_=re.compile(r"date|time|when", re.I))
        if date_el:
            item["date"] = date_el.get_text(strip=True)

        if item.get("text"):
            items.append(item)

    return items


def _extract_job_postings(soup: BeautifulSoup, max_items: int) -> list[dict[str, Any]]:
    """Extract job posting information."""
    items = []

    job_containers = soup.find_all(
        ["div", "li", "article"],
        class_=re.compile(r"job|position|opening|vacancy|career", re.I),
    )

    for container in job_containers[:max_items]:
        item: dict[str, Any] = {}

        title_el = container.find(["h2", "h3", "h4", "a"], class_=re.compile(r"title|name|position", re.I))
        if title_el:
            item["title"] = title_el.get_text(strip=True)

        location_el = container.find(class_=re.compile(r"location|city|place", re.I))
        if location_el:
            item["location"] = location_el.get_text(strip=True)

        dept_el = container.find(class_=re.compile(r"department|team|category", re.I))
        if dept_el:
            item["department"] = dept_el.get_text(strip=True)

        desc_el = container.find(class_=re.compile(r"description|summary|snippet", re.I))
        if desc_el:
            item["description"] = desc_el.get_text(strip=True)[:300]

        link = container.find("a", href=True)
        if link:
            item["url"] = link["href"]

        if item.get("title"):
            items.append(item)

    return items


def _extract_articles(soup: BeautifulSoup, max_items: int) -> list[dict[str, Any]]:
    """Extract news articles / blog posts."""
    items = []

    article_containers = soup.find_all(
        ["article", "div"],
        class_=re.compile(r"article|post|story|news|entry", re.I),
    )

    # Fallback: try <article> tags directly
    if not article_containers:
        article_containers = soup.find_all("article")

    for container in article_containers[:max_items]:
        item: dict[str, Any] = {}

        title_el = container.find(["h1", "h2", "h3", "a"])
        if title_el:
            item["title"] = title_el.get_text(strip=True)

        # Extract first paragraph as summary
        summary_el = container.find("p")
        if summary_el:
            item["summary"] = summary_el.get_text(strip=True)[:300]

        date_el = container.find(["time", "span"], class_=re.compile(r"date|time|published", re.I))
        if date_el:
            item["date"] = date_el.get_text(strip=True)
            if date_el.get("datetime"):
                item["datetime"] = date_el["datetime"]

        author_el = container.find(class_=re.compile(r"author|byline|writer", re.I))
        if author_el:
            item["author"] = author_el.get_text(strip=True)

        link = container.find("a", href=True)
        if link:
            item["url"] = link["href"]

        if item.get("title"):
            items.append(item)

    return items


def _extract_custom(soup: BeautifulSoup, selectors: dict[str, str], max_items: int) -> list[dict[str, Any]]:
    """Extract data using custom CSS selectors."""
    items = []

    # Use the first selector as the container selector
    container_selector = selectors.get("container", "body")
    containers = soup.select(container_selector)[:max_items]

    for container in containers:
        item: dict[str, Any] = {}
        for field_name, selector in selectors.items():
            if field_name == "container":
                continue
            el = container.select_one(selector)
            if el:
                item[field_name] = el.get_text(strip=True)
        if item:
            items.append(item)

    return items


def _auto_extract(soup: BeautifulSoup, url: str, max_items: int) -> list[dict[str, Any]]:
    """Auto-detect content type and extract accordingly."""
    page_text = soup.get_text(separator=" ", strip=True).lower()
    domain = urlparse(url).netloc.lower()

    # Heuristic detection
    if any(kw in domain for kw in ["amazon", "ebay", "walmart", "target", "shop"]):
        return _extract_prices(soup, max_items)
    elif any(kw in page_text[:500] for kw in ["review", "rating", "stars", "feedback"]):
        return _extract_reviews(soup, max_items)
    elif any(kw in domain for kw in ["linkedin", "indeed", "glassdoor", "careers"]):
        return _extract_job_postings(soup, max_items)
    elif any(kw in domain for kw in ["news", "blog", "medium", "techcrunch"]):
        return _extract_articles(soup, max_items)
    else:
        # Generic: extract all links with text as a structured list
        items = []
        for link in soup.find_all("a", href=True)[:max_items]:
            text = link.get_text(strip=True)
            if text and len(text) > 10:
                items.append({"text": text, "url": link["href"]})
        return items
