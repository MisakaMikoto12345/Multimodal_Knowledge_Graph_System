"""CrawlEngine — orchestrates web search → fetch → filter → ingest."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from graphiti_core import Graphiti

from ..ingestion.orchestrator import IngestionOrchestrator
from ..multimodal.router import MediaRouter
from .query_planner import plan_queries
from .searcher import tavily_search
from .content_extractor import extract_content
from .relevance_filter import filter_by_relevance

logger = logging.getLogger(__name__)


class CrawlRequest(BaseModel):
    query: str
    urls: list[str] | None = None
    max_pages: int = 10
    group_id: str | None = None
    auto_ingest: bool = True


class CrawlResult(BaseModel):
    pages_crawled: int = 0
    pages_ingested: int = 0
    episodes_created: int = 0
    summary: str = ""
    errors: list[str] = Field(default_factory=list)


class CrawlEngine:
    """End-to-end web crawl → knowledge graph ingestion."""

    def __init__(
        self,
        graphiti: Graphiti,
        router: MediaRouter,
        openai_client=None,
        tavily_api_key: str | None = None,
    ):
        self.graphiti = graphiti
        self.orchestrator = IngestionOrchestrator(graphiti, router)
        self._client = openai_client
        self._tavily_key = tavily_api_key

    async def _get_client(self):
        if self._client is None:
            import httpx
            from openai import AsyncOpenAI
            from core.config import get_settings

            s = get_settings()
            http = httpx.AsyncClient(trust_env=False, timeout=120.0)
            self._client = AsyncOpenAI(
                api_key=s.openai_api_key,
                base_url=s.openai_base_url,
                http_client=http,
            )
            if not self._tavily_key:
                self._tavily_key = s.tavily_api_key
        return self._client

    async def crawl(self, request: CrawlRequest) -> CrawlResult:
        client = await self._get_client()
        result = CrawlResult()

        # Step 1: plan queries
        plan = await plan_queries(client, request.query)
        search_queries = plan.get("search_queries", [request.query])
        target_urls = list(set((request.urls or []) + plan.get("target_urls", [])))

        # Step 2: search
        all_urls: list[str] = list(target_urls)
        if self._tavily_key:
            for q in search_queries[:3]:
                try:
                    results = await tavily_search(q, self._tavily_key, max_results=5)
                    all_urls.extend(r.url for r in results)
                except Exception as e:
                    result.errors.append(f"Search failed for '{q}': {e}")
        all_urls = list(dict.fromkeys(all_urls))[:request.max_pages]

        # Step 3: fetch & extract
        pages = []
        for url in all_urls:
            page = await extract_content(url)
            if page:
                pages.append(page)
        result.pages_crawled = len(pages)

        # Step 4: relevance filter
        if pages:
            pages = await filter_by_relevance(client, pages, request.query)

        # Step 5: ingest
        if request.auto_ingest and pages:
            for page in pages:
                try:
                    report = await self.orchestrator.ingest_text(
                        text=page.text,
                        name=page.title or page.url,
                        group_id=request.group_id,
                        source_description=f"Web crawl: {page.url}",
                        reference_time=datetime.now(timezone.utc),
                    )
                    result.episodes_created += report.episodes_created
                    result.pages_ingested += 1
                except Exception as e:
                    result.errors.append(f"Ingest failed for {page.url}: {e}")

        result.summary = (
            f"Crawled {result.pages_crawled} pages, "
            f"ingested {result.pages_ingested}, "
            f"created {result.episodes_created} episodes"
        )
        return result
