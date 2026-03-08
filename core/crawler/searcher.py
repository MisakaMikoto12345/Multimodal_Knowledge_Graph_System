"""Search engine API wrapper — Tavily by default."""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    score: float = 0.0


async def tavily_search(
    query: str,
    api_key: str,
    max_results: int = 5,
) -> list[SearchResult]:
    """Search the web using Tavily API."""
    try:
        from tavily import AsyncTavilyClient
    except ImportError:
        raise ImportError("Install tavily-python: pip install tavily-python")

    client = AsyncTavilyClient(api_key=api_key)
    response = await client.search(query=query, max_results=max_results)

    results: list[SearchResult] = []
    for item in response.get("results", []):
        results.append(SearchResult(
            title=item.get("title", ""),
            url=item.get("url", ""),
            snippet=item.get("content", ""),
            score=item.get("score", 0.0),
        ))
    logger.info("Tavily search '%s': %d results", query, len(results))
    return results
