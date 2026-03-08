"""API request/response models for ontology management."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CreateSchemaRequest(BaseModel):
    name: str
    description: str = ""
    version: str = "1.0.0"


class SchemaResponse(BaseModel):
    name: str
    version: str = ""
    description: str = ""
    entity_types: dict[str, Any] = Field(default_factory=dict)
    edge_types: dict[str, Any] = Field(default_factory=dict)
    synonym_map: dict[str, str] = Field(default_factory=dict)


class AddEntityTypeRequest(BaseModel):
    schema_name: str
    name: str
    display_name: str = ""
    description: str = ""
    parent_type: str | None = None
    properties: dict[str, dict] | None = None
    aliases: list[str] | None = None


class AddEdgeTypeRequest(BaseModel):
    schema_name: str
    name: str
    display_name: str = ""
    description: str = ""
    source_entity_types: list[str] | None = None
    target_entity_types: list[str] | None = None
    properties: dict[str, dict] | None = None
    aliases: list[str] | None = None
    cardinality: str = "many-to-many"


class AddSynonymRequest(BaseModel):
    schema_name: str
    alias: str
    canonical: str
