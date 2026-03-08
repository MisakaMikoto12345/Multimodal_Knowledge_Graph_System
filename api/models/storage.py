"""API models for storage / export / reasoning endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Any


class ExportRequest(BaseModel):
    format: str = "rdf_xml"  # rdf_xml | turtle | json_ld
    group_ids: list[str] | None = None


class ExportResponse(BaseModel):
    format: str
    content: str
    size: int = 0


class PathQueryRequest(BaseModel):
    source: str
    target: str
    max_depth: int = 4


class InferenceRequest(BaseModel):
    rule_names: list[str] | None = None
    dry_run: bool = True


class InferenceResultModel(BaseModel):
    rule_name: str
    count: int = 0
    inferred_edges: list[dict[str, Any]] = Field(default_factory=list)


class CacheStatsResponse(BaseModel):
    size: int = 0
    max_size: int = 0
    ttl_seconds: int = 0
    hits: int = 0
    misses: int = 0
    hit_rate: float = 0.0
