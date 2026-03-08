"""Web crawl API routes."""

from __future__ import annotations

from fastapi import APIRouter

from api.deps import get_crawl_engine
from api.models.crawl import CrawlRequestModel, CrawlResponseModel
from core.crawler.engine import CrawlRequest

router = APIRouter()


@router.post("/", response_model=CrawlResponseModel)
async def crawl_web(req: CrawlRequestModel):
    engine = await get_crawl_engine()
    crawl_req = CrawlRequest(
        query=req.query,
        urls=req.urls,
        max_pages=req.max_pages,
        group_id=req.group_id,
        auto_ingest=req.auto_ingest,
    )
    result = await engine.crawl(crawl_req)

    return CrawlResponseModel(
        pages_crawled=result.pages_crawled,
        pages_ingested=result.pages_ingested,
        episodes_created=result.episodes_created,
        summary=result.summary,
        errors=result.errors,
    )
