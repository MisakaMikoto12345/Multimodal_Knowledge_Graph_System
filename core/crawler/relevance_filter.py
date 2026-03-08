"""LLM-based relevance filtering for crawled content."""

from __future__ import annotations

import json
import logging

from openai import AsyncOpenAI

from .content_extractor import ExtractedPage

logger = logging.getLogger(__name__)

_FILTER_SYSTEM = """\
You are a relevance judge. Given a target topic and a web page's text,
determine if the content is relevant. Return JSON:
{"relevant": true/false, "relevance_score": 0.0-1.0, "reason": "brief explanation"}
Only mark as relevant if the content directly contributes useful knowledge.
"""


async def filter_by_relevance(
    client: AsyncOpenAI,
    pages: list[ExtractedPage],
    target_topic: str,
    threshold: float = 0.5,
    model: str = "gpt-4.1-mini",
) -> list[ExtractedPage]:
    """Keep only pages that are relevant to the target topic."""
    relevant: list[ExtractedPage] = []

    for page in pages:
        preview = page.text[:1500]
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": _FILTER_SYSTEM},
                    {
                        "role": "user",
                        "content": f"Topic: {target_topic}\n\nPage ({page.url}):\n{preview}",
                    },
                ],
                temperature=0.0,
                max_tokens=150,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content or "{}"
            data = json.loads(raw)
            score = float(data.get("relevance_score", 0.0))
            if score >= threshold:
                relevant.append(page)
                logger.info("KEEP %s (score=%.2f)", page.url, score)
            else:
                logger.info("DROP %s (score=%.2f)", page.url, score)
        except Exception as e:
            logger.warning("Relevance check failed for %s: %s — keeping", page.url, e)
            relevant.append(page)

    return relevant
