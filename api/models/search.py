"""Request/response models for search endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str
    group_ids: list[str] | None = None
    limit: int = 10


class SearchResultItem(BaseModel):
    uuid: str
    fact: str
    valid_at: str | None = None
    invalid_at: str | None = None


class SearchResponse(BaseModel):
    results: list[SearchResultItem] = Field(default_factory=list)
    total: int = 0
