"""API models for advanced features: export, reasoning, changelog, expiration, entity ops."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# --- RDF Export ---

class ExportRequest(BaseModel):
    format: str = "rdf_xml"  # rdf_xml | turtle | json_ld
    group_ids: list[str] | None = None


class ExportResponse(BaseModel):
    format: str
    content: str
    node_count: int = 0
    edge_count: int = 0


# --- Reasoning ---

class PathRequest(BaseModel):
    source: str
    target: str
    max_depth: int = 4


class InferenceRequest(BaseModel):
    rule_names: list[str] | None = None
    dry_run: bool = True


class InferenceResultResponse(BaseModel):
    rule_name: str
    count: int = 0
    inferred_edges: list[dict[str, Any]] = Field(default_factory=list)


# --- Change Log ---

class ChangeLogQuery(BaseModel):
    item_uuid: str | None = None
    group_id: str | None = None
    action: str | None = None
    limit: int = 100
    offset: int = 0


# --- Expiration ---

class ExpirationRunRequest(BaseModel):
    policy_names: list[str] | None = None
    dry_run: bool = True


class ExpirationPolicyRequest(BaseModel):
    name: str
    description: str = ""
    ttl_days: int = 365
    entity_types: list[str] = Field(default_factory=list)
    edge_types: list[str] = Field(default_factory=list)
    group_ids: list[str] = Field(default_factory=list)
    enabled: bool = True


# --- Entity Disambiguation ---

class DisambiguateRequest(BaseModel):
    mention: str
    context: str = ""
    candidates: list[dict[str, Any]] = Field(default_factory=list)


class AlignRequest(BaseModel):
    group_ids: list[str]
    similarity_threshold: float = 0.85
    max_candidates: int = 50
    writeback: bool = False
    writeback_dry_run: bool = True
    writeback_min_confidence: float = 0.9
    require_llm_verified: bool = True


# --- Scheduler ---

class RunTaskRequest(BaseModel):
    task_name: str
