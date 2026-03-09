"""API models for quality control endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QualityCheckRequest(BaseModel):
    group_ids: list[str] | None = None


class QualityIssueResponse(BaseModel):
    issue_type: str
    severity: str
    entity_uuid: str = ""
    entity_name: str = ""
    description: str = ""
    suggestion: str = ""


class QualityReportResponse(BaseModel):
    total_nodes: int = 0
    total_edges: int = 0
    total_episodes: int = 0
    quality_score: float = 1.0
    issues_total: int = 0
    errors: int = 0
    warnings: int = 0
    info: int = 0
    by_type: dict[str, int] = Field(default_factory=dict)
    issues: list[QualityIssueResponse] = Field(default_factory=list)


class FixOrphansRequest(BaseModel):
    group_ids: list[str] | None = None
    dry_run: bool = True


class FixSummariesRequest(BaseModel):
    group_ids: list[str] | None = None
    dry_run: bool = True
