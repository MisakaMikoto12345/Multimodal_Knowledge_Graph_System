"""Clean web content extraction — uses trafilatura for high-quality text."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)


@dataclass
class ExtractedPage:
    url: str
    title: str
    text: str
    metadata: dict


async def extract_content(url: str) -> ExtractedPage | None:
    """Fetch a URL and extract the main textual content."""
    try:
        import trafilatura
    except ImportError:
        raise ImportError("Install trafilatura: pip install trafilatura")

    try:
        async with httpx.AsyncClient(
            trust_env=False, timeout=httpx.Timeout(30.0), follow_redirects=True
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            html = resp.text
    except Exception as e:
        logger.warning("Failed to fetch %s: %s", url, e)
        return None

    text = trafilatura.extract(html, include_comments=False, include_tables=True) or ""
    if not text.strip():
        logger.info("No text extracted from %s", url)
        return None

    metadata = trafilatura.extract_metadata(html)
    title = ""
    if metadata:
        title = getattr(metadata, "title", "") or ""

    return ExtractedPage(url=url, title=title, text=text, metadata={"source_url": url})
