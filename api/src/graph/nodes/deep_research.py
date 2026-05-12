"""Deep Research agent — autonomous multi-step web intelligence gathering.

The Deep Research agent performs iterative research cycles:
1. Plan: Break the research question into sub-queries
2. Search: Execute web searches across multiple angles
3. Scrape: Deep-dive into the most promising results
4. Synthesize: Extract structured findings
5. Validate: Cross-reference across sources
6. Iterate: If gaps remain, refine queries and repeat (max 3 cycles)

This agent handles all "web_intel" tasks from the orchestrator:
- Competitor intelligence
- Market trend research
- News and event monitoring
- Patent/trademark tracking
- Social media sentiment
- Supply chain risk signals
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ...settings import settings
from ...llm import get_llm
from ...shared_context import SharedContext
from ...tools.web_search import web_search, search_multiple
from ...tools.web_scraper import web_scrape, multi_scrape
from ...tools.news_api import fetch_news, fetch_trends, fetch_financial_news
from ..state import BIState, StreamEvent, ErrorEvent, StepResult

logger = logging.getLogger(__name__)

# Maximum research iterations before stopping
MAX_RESEARCH_CYCLES = 3

# Maximum pages to scrape per cycle
MAX_SCRAPES_PER_CYCLE = 5

PLANNER_PROMPT = """You are a Deep Research agent planning a research investigation.

Given a research objective, produce a research plan with:
1. Multiple search queries approaching the topic from different angles
2. Specific sources/domains to prioritize
3. What structured data to extract from results

## RESPONSE FORMAT (JSON only):
{
  "research_objective": "Clear statement of what we're investigating",
  "search_queries": [
    {"query": "search string", "type": "general|news|social|academic", "time_range": "day|week|month|year|null", "site_filter": "optional domain"}
  ],
  "priority_sources": ["domains to prioritize for scraping"],
  "extraction_targets": ["What specific data points to look for"],
  "success_criteria": "How do we know we have enough information"
}

Generate 3-7 search queries that cover:
- Direct searches for the core topic
- Related/adjacent searches for context
- Competitor/alternative searches for comparison
- Recent news/developments
- Expert opinions / analysis pieces"""

SYNTHESIZER_PROMPT = """You are a Deep Research agent synthesizing findings from multiple web sources.

Given raw search results and scraped content, produce a structured intelligence report.

## RESPONSE FORMAT (JSON only):
{
  "key_findings": [
    {
      "finding": "Clear factual statement",
      "confidence": "high|medium|low",
      "sources": ["url1", "url2"],
      "evidence": "Supporting quote or data point"
    }
  ],
  "data_points": [
    {"metric": "name", "value": "value", "source": "url", "date": "when"}
  ],
  "trends": [
    {"trend": "description", "direction": "up|down|stable", "timeframe": "period"}
  ],
  "competitive_intel": [
    {"competitor": "name", "insight": "what we learned", "source": "url"}
  ],
  "gaps": ["What we couldn't find or verify"],
  "recommendations": ["Suggested actions based on findings"],
  "overall_confidence": 0.0-1.0,
  "sources_analyzed": 0
}"""

REFINEMENT_PROMPT = """You are a Deep Research agent evaluating whether more research is needed.

Given the current findings and the original objective, determine if:
1. We have sufficient information to answer the question → stop
2. There are critical gaps that require additional searches → continue

If continuing, provide refined search queries targeting the gaps.

## RESPONSE FORMAT (JSON only):
{
  "sufficient": true/false,
  "reasoning": "Why we should stop or continue",
  "gaps_identified": ["What's missing"],
  "refined_queries": [
    {"query": "new search string", "type": "general|news", "rationale": "why this query"}
  ]
}"""


async def deep_research_node(state: BIState) -> dict:
    """Execute deep research with iterative search-scrape-synthesize cycles."""
    session_id = state.get("session_id", "unknown")
    current_step_id = state.get("current_step_id", "")
    execution_plan = state.get("execution_plan")
    user_query = state.get("user_query", "")

    logger.info(f"[{session_id}] Deep Research starting: {current_step_id}")

    events: list[StreamEvent] = [
        {"node": "deep_research", "status": "start",
         "message": "Initiating deep research investigation...", "data": None}
    ]

    # Determine research objective from step or user query
    current_step = None
    if execution_plan and execution_plan.get("steps"):
        for step in execution_plan["steps"]:
            if step["step_id"] == current_step_id:
                current_step = step
                break

    research_objective = ""
    if current_step:
        research_objective = current_step.get("description", "")
        research_inputs = current_step.get("inputs", {})
    else:
        research_objective = user_query
        research_inputs = {}

    try:
        ctx = SharedContext(session_id)
        llm = get_llm("specialist", temperature=0.1, max_tokens=3000)

        # ── PHASE 1: Plan the research ──
        events.append(
            {"node": "deep_research", "status": "progress",
             "message": "Planning research strategy...", "data": None}
        )

        research_plan = await _plan_research(llm, research_objective, research_inputs)

        if not research_plan or not research_plan.get("search_queries"):
            return _error_result("Failed to generate research plan", events)

        # ── PHASE 2: Iterative research cycles ──
        all_search_results: list[dict] = []
        all_scraped_content: list[dict] = []
        all_findings: dict[str, Any] = {}

        for cycle in range(MAX_RESEARCH_CYCLES):
            logger.info(f"[{session_id}] Research cycle {cycle + 1}/{MAX_RESEARCH_CYCLES}")

            events.append(
                {"node": "deep_research", "status": "progress",
                 "message": f"Research cycle {cycle + 1}: searching {len(research_plan['search_queries'])} queries...",
                 "data": {"cycle": cycle + 1}}
            )

            # Execute searches
            queries = [q["query"] for q in research_plan["search_queries"]]
            search_results = await search_multiple(
                queries=queries,
                num_results_per_query=7,
                search_type="general",
            )
            all_search_results.extend(search_results)

            # Select top URLs to scrape (prioritize by relevance and source priority)
            urls_to_scrape = _select_urls_to_scrape(
                search_results,
                research_plan.get("priority_sources", []),
                already_scraped=[s.get("url", "") for s in all_scraped_content],
            )

            events.append(
                {"node": "deep_research", "status": "progress",
                 "message": f"Deep-scraping {len(urls_to_scrape)} pages...",
                 "data": {"urls": len(urls_to_scrape)}}
            )

            # Scrape selected pages
            if urls_to_scrape:
                scraped = await multi_scrape(
                    urls=urls_to_scrape,
                    extraction_mode="auto",
                    max_items_per_page=30,
                )
                all_scraped_content.extend(scraped)

            # Synthesize current findings
            events.append(
                {"node": "deep_research", "status": "progress",
                 "message": f"Synthesizing findings from {len(all_search_results)} searches and {len(all_scraped_content)} pages...",
                 "data": None}
            )

            all_findings = await _synthesize_findings(
                llm, research_objective, all_search_results, all_scraped_content
            )

            # Check if we need more research
            if cycle < MAX_RESEARCH_CYCLES - 1:
                refinement = await _evaluate_completeness(
                    llm, research_objective, all_findings
                )

                if refinement.get("sufficient", True):
                    logger.info(f"[{session_id}] Research sufficient after cycle {cycle + 1}")
                    break

                # Update plan with refined queries
                refined_queries = refinement.get("refined_queries", [])
                if refined_queries:
                    research_plan["search_queries"] = [
                        {"query": q["query"], "type": q.get("type", "general"),
                         "time_range": None, "site_filter": None}
                        for q in refined_queries
                    ]
                else:
                    break  # No new queries to try

        # ── PHASE 3: Save results ──
        research_report = {
            "objective": research_objective,
            "findings": all_findings,
            "sources_searched": len(all_search_results),
            "pages_scraped": len(all_scraped_content),
            "research_cycles": cycle + 1,
            "search_queries_used": [q["query"] for sr in all_search_results for q in [{"query": sr.get("query", "")}]],
        }

        # Save full report as artifact
        artifact_id = ctx.save_json(
            research_report,
            created_by="deep_research",
            description=f"Deep research: {research_objective[:60]}",
            tags=["research", "web_intel", current_step_id],
        )

        # Also save as raw_data for downstream agents
        raw_data = {
            "research_findings": all_findings.get("key_findings", []),
            "data_points": all_findings.get("data_points", []),
            "trends": all_findings.get("trends", []),
            "competitive_intel": all_findings.get("competitive_intel", []),
            "source_count": len(all_scraped_content),
            "confidence": all_findings.get("overall_confidence", 0.7),
        }

        # Build step result
        step_result = StepResult(
            step_id=current_step_id,
            agent="deep_research",
            status="success",
            artifact_ids=[artifact_id],
            summary=(
                f"Deep research complete: {len(all_findings.get('key_findings', []))} findings, "
                f"{len(all_scraped_content)} pages analyzed across {cycle + 1} cycles"
            ),
            confidence=all_findings.get("overall_confidence", 0.7),
            metadata={
                "research_cycles": cycle + 1,
                "pages_scraped": len(all_scraped_content),
                "findings_count": len(all_findings.get("key_findings", [])),
                "gaps": all_findings.get("gaps", []),
            },
        )

        events.append(
            {"node": "deep_research", "status": "complete",
             "message": (
                 f"Research complete: {len(all_findings.get('key_findings', []))} findings "
                 f"from {len(all_scraped_content)} sources"
             ),
             "data": {
                 "artifact_id": artifact_id,
                 "findings": len(all_findings.get("key_findings", [])),
                 "confidence": all_findings.get("overall_confidence", 0.7),
             }}
        )

        return {
            "raw_data": raw_data,
            "step_results": [step_result],
            "artifact_summary": ctx.get_summary(),
            "confidence": min(state.get("confidence", 1.0), all_findings.get("overall_confidence", 0.7)),
            "stream_events": events,
        }

    except Exception as e:
        logger.error(f"[{session_id}] Deep Research error: {e}")
        return _error_result(str(e), events)


# ─── Private helpers ─────────────────────────────────────────────────────────────

async def _plan_research(
    llm: ChatAnthropic, objective: str, inputs: dict
) -> dict[str, Any]:
    """Use LLM to plan the research strategy."""
    context = f"Research objective: {objective}"
    if inputs:
        context += f"\nAdditional context: {json.dumps(inputs, default=str)[:500]}"

    try:
        response = await llm.ainvoke([
            SystemMessage(content=PLANNER_PROMPT),
            HumanMessage(content=context),
        ])
        content = _parse_json_response(response.content)
        return json.loads(content)
    except Exception as e:
        logger.error(f"Research planning failed: {e}")
        # Fallback: generate basic queries from the objective
        words = objective.split()[:10]
        return {
            "research_objective": objective,
            "search_queries": [
                {"query": objective, "type": "general", "time_range": None, "site_filter": None},
                {"query": f"{objective} news", "type": "news", "time_range": "month", "site_filter": None},
                {"query": f"{objective} analysis", "type": "general", "time_range": None, "site_filter": None},
            ],
            "priority_sources": [],
            "extraction_targets": [],
            "success_criteria": "Found relevant information",
        }


async def _synthesize_findings(
    llm: ChatAnthropic,
    objective: str,
    search_results: list[dict],
    scraped_content: list[dict],
) -> dict[str, Any]:
    """Synthesize all gathered data into structured findings."""
    # Build context from search results
    search_summary = []
    for sr in search_results:
        for result in sr.get("results", [])[:5]:
            search_summary.append(
                f"- [{result.get('source', '?')}] {result.get('title', '')} — {result.get('snippet', '')[:150]}"
            )

    # Build context from scraped content
    scrape_summary = []
    for sc in scraped_content[:MAX_SCRAPES_PER_CYCLE]:
        if isinstance(sc, dict):
            title = sc.get("title", "")
            items = sc.get("items", [])
            text = sc.get("raw_text", "")[:300]
            url = sc.get("url", "")
            scrape_summary.append(f"\n[Source: {url}]\nTitle: {title}")
            if items:
                for item in items[:5]:
                    scrape_summary.append(f"  • {json.dumps(item, default=str)[:200]}")
            elif text:
                scrape_summary.append(f"  Content: {text}")

    context = f"""Research objective: {objective}

## Search Results ({len(search_summary)} entries):
{chr(10).join(search_summary[:50])}

## Scraped Page Content ({len(scrape_summary)} pages):
{chr(10).join(scrape_summary[:30])}

Synthesize these into structured findings."""

    try:
        response = await llm.ainvoke([
            SystemMessage(content=SYNTHESIZER_PROMPT),
            HumanMessage(content=context[:12000]),  # Limit context to avoid token overflow
        ])
        content = _parse_json_response(response.content)
        findings = json.loads(content)
        findings["sources_analyzed"] = len(scraped_content)
        return findings
    except Exception as e:
        logger.error(f"Synthesis failed: {e}")
        return {
            "key_findings": [{"finding": f"Research gathered {len(scraped_content)} sources but synthesis failed: {e}", "confidence": "low", "sources": [], "evidence": ""}],
            "data_points": [],
            "trends": [],
            "competitive_intel": [],
            "gaps": ["Synthesis incomplete"],
            "recommendations": [],
            "overall_confidence": 0.4,
            "sources_analyzed": len(scraped_content),
        }


async def _evaluate_completeness(
    llm: ChatAnthropic, objective: str, findings: dict
) -> dict[str, Any]:
    """Evaluate if the research is complete or needs another cycle."""
    context = f"""Research objective: {objective}

Current findings summary:
- Key findings: {len(findings.get('key_findings', []))}
- Data points: {len(findings.get('data_points', []))}
- Gaps identified: {findings.get('gaps', [])}
- Overall confidence: {findings.get('overall_confidence', 0)}

Should we continue researching or is this sufficient?"""

    try:
        response = await llm.ainvoke([
            SystemMessage(content=REFINEMENT_PROMPT),
            HumanMessage(content=context),
        ])
        content = _parse_json_response(response.content)
        return json.loads(content)
    except Exception as e:
        logger.warning(f"Completeness evaluation failed: {e}")
        return {"sufficient": True, "reasoning": "Evaluation failed, proceeding with current findings"}


def _select_urls_to_scrape(
    search_results: list[dict],
    priority_sources: list[str],
    already_scraped: list[str],
) -> list[str]:
    """Select the most promising URLs to scrape from search results."""
    scored_urls: list[tuple[float, str]] = []

    for sr in search_results:
        for result in sr.get("results", []):
            url = result.get("url", "")
            if not url or url in already_scraped:
                continue
            if not url.startswith("http"):
                continue

            # Score based on relevance signals
            score = 1.0

            # Boost priority sources
            from urllib.parse import urlparse
            domain = urlparse(url).netloc.lower()
            if any(ps in domain for ps in priority_sources):
                score += 2.0

            # Boost based on position (earlier = more relevant)
            position = result.get("position", 10)
            score += max(0, (10 - position) * 0.2)

            # Boost news results
            if result.get("type") == "news":
                score += 1.0

            # Penalize PDFs and non-HTML
            if url.endswith(".pdf") or url.endswith(".doc"):
                score -= 1.0

            scored_urls.append((score, url))

    # Sort by score, take top N
    scored_urls.sort(key=lambda x: x[0], reverse=True)
    return [url for _, url in scored_urls[:MAX_SCRAPES_PER_CYCLE]]


def _parse_json_response(content: str) -> str:
    """Extract JSON from LLM response (handles markdown wrapping)."""
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0]
    elif "```" in content:
        content = content.split("```")[1].split("```")[0]
    return content.strip()


def _error_result(message: str, events: list[StreamEvent]) -> dict:
    """Build a partial result — deep research gracefully degrades."""
    events.append(
        {"node": "deep_research", "status": "complete", "message": f"Research limited: {message[:60]}", "data": None}
    )
    # Return partial data so pipeline can continue (don't block downstream agents)
    step_result = StepResult(
        step_id="deep_research",
        agent="deep_research",
        status="partial",
        artifact_ids=[],
        summary=f"Limited research: {message[:80]}",
        confidence=0.4,
        metadata={"limitation": message[:200]},
    )
    return {
        "raw_data": {"research_findings": [{"finding": message, "confidence": "low", "sources": [], "evidence": "Research yielded limited results"}], "data_points": [], "trends": [], "competitive_intel": [], "source_count": 0, "confidence": 0.4},
        "step_results": [step_result],
        "stream_events": events,
    }
