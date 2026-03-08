"""Request/response models for crawl endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CrawlRequestModel(BaseModel):
    query: str
    urls: list[str] | None = None
    max_pages: int = 10
    group_id: str | None = None
    auto_ingest: bool = True


class CrawlResponseModel(BaseModel):
    pages_crawled: int
    pages_ingested: int
    episodes_created: int
    summary: str
    errors: list[str] = Field(default_factory=list)
