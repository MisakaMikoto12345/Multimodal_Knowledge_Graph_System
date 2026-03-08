"""LLM-powered query planner — turns user intent into search strategies."""

from __future__ import annotations

import json
import logging

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

_PLANNER_SYSTEM = """\
You are a search strategist for a knowledge graph web crawler.
Given a user's information need, generate:
{
  "search_queries": ["query1", "query2", ...],
  "target_urls": [],
  "max_results_per_query": 5
}
- search_queries: 2-5 well-crafted search engine queries (varied phrasing)
- target_urls: if the user mentioned specific URLs, list them
- max_results_per_query: how many top results to fetch per query
"""


async def plan_queries(
    client: AsyncOpenAI,
    instruction: str,
    model: str = "gpt-4.1-mini",
) -> dict:
    """Convert a natural-language crawl instruction into search queries."""
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _PLANNER_SYSTEM},
            {"role": "user", "content": instruction},
        ],
        temperature=0.2,
        max_tokens=400,
        response_format={"type": "json_object"},
    )

    raw = resp.choices[0].message.content or "{}"
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"search_queries": [instruction], "target_urls": [], "max_results_per_query": 5}
