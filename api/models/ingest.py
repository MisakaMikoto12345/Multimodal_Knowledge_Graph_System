"""Request/response models for ingestion endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TextIngestRequest(BaseModel):
    text: str
    name: str = "text-input"
    group_id: str | None = None
    source_description: str | None = None
    extraction_instructions: str | None = None
    entity_types: list[str] | None = None
    edge_types: list[str] | None = None
    schema_name: str | None = None


class NLIngestRequest(BaseModel):
    """Natural-language ingestion — user describes what to do."""
    instruction: str
    text: str | None = None
    file_path: str | None = None


class IngestResponse(BaseModel):
    episodes_created: int
    total_chunks: int
    source_files: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    processing_logs: list[str] = Field(default_factory=list)
    processed_text_previews: list[dict] = Field(default_factory=list)
    chunk_details: list[dict] = Field(default_factory=list)
    dedup_summary: list[dict] = Field(default_factory=list)
    alignment_proposals: list[dict] = Field(default_factory=list)
