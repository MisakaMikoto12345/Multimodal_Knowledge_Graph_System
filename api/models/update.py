"""API models for continuous update endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Any


class ChangeLogQuery(BaseModel):
    item_uuid: str | None = None
    group_id: str | None = None
    action: str | None = None
    limit: int = 100
    offset: int = 0


class ChangeLogResponse(BaseModel):
    entries: list[dict[str, Any]] = Field(default_factory=list)
    total: int = 0


class ExpirationPolicyModel(BaseModel):
    name: str
    description: str = ""
    ttl_days: int = 365
    entity_types: list[str] = Field(default_factory=list)
    edge_types: list[str] = Field(default_factory=list)
    group_ids: list[str] = Field(default_factory=list)
    enabled: bool = True


class ExpirationRunRequest(BaseModel):
    policy_names: list[str] | None = None
    dry_run: bool = True


class ExpirationResultModel(BaseModel):
    policy_name: str
    edges_expired: int = 0
    edges_checked: int = 0


class SchedulerTaskModel(BaseModel):
    name: str
    description: str = ""
    interval_seconds: int = 3600
    enabled: bool = True
    last_run: str | None = None
    run_count: int = 0
    last_error: str | None = None
