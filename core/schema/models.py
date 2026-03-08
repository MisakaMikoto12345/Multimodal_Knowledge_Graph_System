"""Data models for ontology / schema definitions."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from graphiti_core.utils.datetime_utils import utc_now


class PropertyConstraint(BaseModel):
    """Constraint on a single property of an entity or edge type."""

    data_type: str = "str"
    required: bool = False
    unique: bool = False
    cardinality: str = "one"  # one | many
    default: Any = None
    description: str = ""


class EntityTypeDefinition(BaseModel):
    """Persistent definition of an entity type (class) in the ontology."""

    name: str
    display_name: str = ""
    description: str = ""
    parent_type: str | None = None
    properties: dict[str, PropertyConstraint] = Field(default_factory=dict)
    aliases: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    def all_names(self) -> set[str]:
        """Return the canonical name plus all aliases."""
        return {self.name, *self.aliases}


class EdgeTypeDefinition(BaseModel):
    """Persistent definition of a relationship type in the ontology."""

    name: str
    display_name: str = ""
    description: str = ""
    source_entity_types: list[str] = Field(default_factory=list)
    target_entity_types: list[str] = Field(default_factory=list)
    properties: dict[str, PropertyConstraint] = Field(default_factory=dict)
    aliases: list[str] = Field(default_factory=list)
    cardinality: str = "many-to-many"  # one-to-one | one-to-many | many-to-many
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class OntologySchema(BaseModel):
    """Complete ontology definition for a knowledge domain."""

    name: str = "default"
    version: str = "1.0.0"
    description: str = ""
    entity_types: dict[str, EntityTypeDefinition] = Field(default_factory=dict)
    edge_types: dict[str, EdgeTypeDefinition] = Field(default_factory=dict)
    synonym_map: dict[str, str] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    def resolve_entity_type(self, name: str) -> str:
        """Resolve synonyms/aliases to canonical entity type name."""
        if name in self.entity_types:
            return name
        if name in self.synonym_map:
            return self.synonym_map[name]
        for et in self.entity_types.values():
            if name in et.aliases:
                return et.name
        return name

    def resolve_edge_type(self, name: str) -> str:
        if name in self.edge_types:
            return name
        if name in self.synonym_map:
            return self.synonym_map[name]
        for et in self.edge_types.values():
            if name in et.aliases:
                return et.name
        return name

    def validate_edge(self, edge_type: str, source_type: str, target_type: str) -> list[str]:
        """Validate an edge against schema constraints. Returns list of violations."""
        violations = []
        edef = self.edge_types.get(edge_type)
        if edef is None:
            return violations
        if edef.source_entity_types and source_type not in edef.source_entity_types:
            violations.append(
                f"Edge '{edge_type}' does not allow source type '{source_type}', "
                f"expected one of {edef.source_entity_types}"
            )
        if edef.target_entity_types and target_type not in edef.target_entity_types:
            violations.append(
                f"Edge '{edge_type}' does not allow target type '{target_type}', "
                f"expected one of {edef.target_entity_types}"
            )
        return violations
