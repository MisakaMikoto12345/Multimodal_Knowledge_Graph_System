"""Ontology manager — CRUD operations on schema definitions with persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, create_model

from graphiti_core import Graphiti
from graphiti_core.utils.datetime_utils import utc_now

from .models import (
    EdgeTypeDefinition,
    EntityTypeDefinition,
    OntologySchema,
    PropertyConstraint,
)

logger = logging.getLogger(__name__)

_DEFAULT_SCHEMA_DIR = Path(__file__).resolve().parent.parent.parent / "schemas"


class OntologyManager:
    """Manages ontology schemas with YAML file + Neo4j persistence."""

    def __init__(self, graphiti: Graphiti | None = None, schema_dir: Path | None = None):
        self.graphiti = graphiti
        self.schema_dir = schema_dir or _DEFAULT_SCHEMA_DIR
        self.schema_dir.mkdir(parents=True, exist_ok=True)
        self._schemas: dict[str, OntologySchema] = {}

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create_schema(self, name: str, description: str = "", version: str = "1.0.0") -> OntologySchema:
        schema = OntologySchema(name=name, description=description, version=version)
        self._schemas[name] = schema
        self._save_to_yaml(schema)
        return schema

    def get_schema(self, name: str) -> OntologySchema | None:
        if name in self._schemas:
            return self._schemas[name]
        schema = self._load_from_yaml(name)
        if schema:
            self._schemas[name] = schema
        return schema

    def list_schemas(self) -> list[str]:
        yamls = list(self.schema_dir.glob("*.yaml")) + list(self.schema_dir.glob("*.yml"))
        return sorted({p.stem for p in yamls} | set(self._schemas.keys()))

    def delete_schema(self, name: str) -> bool:
        self._schemas.pop(name, None)
        path = self.schema_dir / f"{name}.yaml"
        if path.exists():
            path.unlink()
            return True
        return False

    # ------------------------------------------------------------------
    # Entity type management
    # ------------------------------------------------------------------

    def add_entity_type(
        self,
        schema_name: str,
        name: str,
        *,
        display_name: str = "",
        description: str = "",
        parent_type: str | None = None,
        properties: dict[str, dict] | None = None,
        aliases: list[str] | None = None,
    ) -> EntityTypeDefinition:
        schema = self._ensure_schema(schema_name)
        props = {}
        if properties:
            for pname, pspec in properties.items():
                props[pname] = PropertyConstraint(**pspec) if isinstance(pspec, dict) else pspec

        edef = EntityTypeDefinition(
            name=name,
            display_name=display_name or name,
            description=description,
            parent_type=parent_type,
            properties=props,
            aliases=aliases or [],
        )
        schema.entity_types[name] = edef
        for alias in edef.aliases:
            schema.synonym_map[alias] = name
        schema.updated_at = utc_now()
        self._save_to_yaml(schema)
        return edef

    def remove_entity_type(self, schema_name: str, type_name: str) -> bool:
        schema = self._ensure_schema(schema_name)
        if type_name in schema.entity_types:
            removed = schema.entity_types.pop(type_name)
            for alias in removed.aliases:
                schema.synonym_map.pop(alias, None)
            schema.updated_at = utc_now()
            self._save_to_yaml(schema)
            return True
        return False

    # ------------------------------------------------------------------
    # Edge type management
    # ------------------------------------------------------------------

    def add_edge_type(
        self,
        schema_name: str,
        name: str,
        *,
        display_name: str = "",
        description: str = "",
        source_entity_types: list[str] | None = None,
        target_entity_types: list[str] | None = None,
        properties: dict[str, dict] | None = None,
        aliases: list[str] | None = None,
        cardinality: str = "many-to-many",
    ) -> EdgeTypeDefinition:
        schema = self._ensure_schema(schema_name)
        props = {}
        if properties:
            for pname, pspec in properties.items():
                props[pname] = PropertyConstraint(**pspec) if isinstance(pspec, dict) else pspec

        edef = EdgeTypeDefinition(
            name=name,
            display_name=display_name or name,
            description=description,
            source_entity_types=source_entity_types or [],
            target_entity_types=target_entity_types or [],
            properties=props,
            aliases=aliases or [],
            cardinality=cardinality,
        )
        schema.edge_types[name] = edef
        for alias in edef.aliases:
            schema.synonym_map[alias] = name
        schema.updated_at = utc_now()
        self._save_to_yaml(schema)
        return edef

    def remove_edge_type(self, schema_name: str, type_name: str) -> bool:
        schema = self._ensure_schema(schema_name)
        if type_name in schema.edge_types:
            removed = schema.edge_types.pop(type_name)
            for alias in removed.aliases:
                schema.synonym_map.pop(alias, None)
            schema.updated_at = utc_now()
            self._save_to_yaml(schema)
            return True
        return False

    # ------------------------------------------------------------------
    # Synonym management
    # ------------------------------------------------------------------

    def add_synonym(self, schema_name: str, alias: str, canonical: str) -> None:
        schema = self._ensure_schema(schema_name)
        schema.synonym_map[alias] = canonical
        if canonical in schema.entity_types:
            et = schema.entity_types[canonical]
            if alias not in et.aliases:
                et.aliases.append(alias)
        if canonical in schema.edge_types:
            et = schema.edge_types[canonical]
            if alias not in et.aliases:
                et.aliases.append(alias)
        schema.updated_at = utc_now()
        self._save_to_yaml(schema)

    def remove_synonym(self, schema_name: str, alias: str) -> bool:
        schema = self._ensure_schema(schema_name)
        canonical = schema.synonym_map.pop(alias, None)
        if canonical is None:
            return False
        if canonical in schema.entity_types:
            et = schema.entity_types[canonical]
            if alias in et.aliases:
                et.aliases.remove(alias)
        if canonical in schema.edge_types:
            et = schema.edge_types[canonical]
            if alias in et.aliases:
                et.aliases.remove(alias)
        schema.updated_at = utc_now()
        self._save_to_yaml(schema)
        return True

    # ------------------------------------------------------------------
    # Graphiti integration — convert ontology to Pydantic models
    # ------------------------------------------------------------------

    _PYDANTIC_TYPE_MAP: dict[str, type] = {
        "str": str,
        "string": str,
        "int": int,
        "integer": int,
        "float": float,
        "number": float,
        "bool": bool,
        "boolean": bool,
    }

    def _resolve_pydantic_type(self, data_type: str) -> Any:
        dt = data_type.strip().lower()
        if dt.endswith("| none") or dt.startswith("optional"):
            base = dt.replace("| none", "").replace("optional[", "").rstrip("]").strip()
            return self._PYDANTIC_TYPE_MAP.get(base, str) | None  # type: ignore[operator]
        return self._PYDANTIC_TYPE_MAP.get(dt, str)

    def _build_pydantic_model(
        self, type_name: str, properties: dict[str, PropertyConstraint], description: str = "",
    ) -> type[BaseModel]:
        field_defs: dict[str, Any] = {}
        field_defs["name"] = (str, ...)
        for fname, prop in properties.items():
            if fname == "name":
                continue
            py_type = self._resolve_pydantic_type(prop.data_type)
            if prop.required:
                field_defs[fname] = (py_type, Field(description=prop.description or ""))
            else:
                default = prop.default if prop.default is not None else None
                nullable_type = py_type | None  # type: ignore[operator]
                field_defs[fname] = (nullable_type, Field(default=default, description=prop.description or ""))
        model = create_model(type_name, **field_defs)  # type: ignore[call-overload]
        if description:
            model.__doc__ = description
        return model

    def to_graphiti_types(self, schema_name: str) -> tuple[list[type[BaseModel]], list[type[BaseModel]]]:
        """Convert ontology schema to (entity_models, edge_models) for Graphiti add_episode."""
        schema = self.get_schema(schema_name)
        if schema is None:
            return [], []

        entity_models: list[type[BaseModel]] = []
        for edef in schema.entity_types.values():
            model = self._build_pydantic_model(edef.name, edef.properties, edef.description)
            entity_models.append(model)

        edge_models: list[type[BaseModel]] = []
        for rdef in schema.edge_types.values():
            model = self._build_pydantic_model(rdef.name, rdef.properties, rdef.description)
            edge_models.append(model)

        return entity_models, edge_models

    def get_extraction_instructions(self, schema_name: str) -> str | None:
        """Generate extraction instructions from ontology for LLM guidance."""
        schema = self.get_schema(schema_name)
        if schema is None:
            return None

        parts: list[str] = []
        if schema.entity_types:
            type_descs = []
            for edef in schema.entity_types.values():
                desc = edef.display_name or edef.name
                if edef.description:
                    desc += f"({edef.description})"
                type_descs.append(desc)
            parts.append(f"请重点识别以下实体类型: {', '.join(type_descs)}")

        if schema.edge_types:
            rel_descs = []
            for rdef in schema.edge_types.values():
                desc = rdef.display_name or rdef.name
                if rdef.description:
                    desc += f"({rdef.description})"
                if rdef.source_entity_types and rdef.target_entity_types:
                    desc += f"[{'/'.join(rdef.source_entity_types)} → {'/'.join(rdef.target_entity_types)}]"
                rel_descs.append(desc)
            parts.append(f"请重点识别以下关系类型: {', '.join(rel_descs)}")

        if schema.synonym_map:
            synonyms = [f"{alias}={canonical}" for alias, canonical in schema.synonym_map.items()]
            parts.append(f"同义词映射: {', '.join(synonyms[:20])}")

        return "\n".join(parts) if parts else None

    # ------------------------------------------------------------------
    # Neo4j persistence (store schema as graph metadata)
    # ------------------------------------------------------------------

    async def sync_to_neo4j(self, schema_name: str) -> None:
        """Persist ontology schema to Neo4j as :OntologyType nodes."""
        if self.graphiti is None:
            return
        schema = self._ensure_schema(schema_name)
        driver = self.graphiti.driver

        for etype in schema.entity_types.values():
            await driver.execute_query(
                """
                MERGE (t:OntologyType {name: $name, kind: 'entity'})
                SET t.display_name = $display_name,
                    t.description = $description,
                    t.parent_type = $parent_type,
                    t.aliases = $aliases,
                    t.properties_json = $properties_json,
                    t.updated_at = datetime()
                """,
                name=etype.name,
                display_name=etype.display_name,
                description=etype.description,
                parent_type=etype.parent_type or "",
                aliases=etype.aliases,
                properties_json=json.dumps(
                    {k: v.model_dump() for k, v in etype.properties.items()}
                ),
            )

        for rtype in schema.edge_types.values():
            await driver.execute_query(
                """
                MERGE (t:OntologyType {name: $name, kind: 'edge'})
                SET t.display_name = $display_name,
                    t.description = $description,
                    t.source_types = $source_types,
                    t.target_types = $target_types,
                    t.aliases = $aliases,
                    t.cardinality = $cardinality,
                    t.properties_json = $properties_json,
                    t.updated_at = datetime()
                """,
                name=rtype.name,
                display_name=rtype.display_name,
                description=rtype.description,
                source_types=rtype.source_entity_types,
                target_types=rtype.target_entity_types,
                aliases=rtype.aliases,
                cardinality=rtype.cardinality,
                properties_json=json.dumps(
                    {k: v.model_dump() for k, v in rtype.properties.items()}
                ),
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_schema(self, name: str) -> OntologySchema:
        schema = self.get_schema(name)
        if schema is None:
            schema = self.create_schema(name)
        return schema

    def _save_to_yaml(self, schema: OntologySchema) -> None:
        path = self.schema_dir / f"{schema.name}.yaml"
        data = json.loads(schema.model_dump_json())
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    def _load_from_yaml(self, name: str) -> OntologySchema | None:
        path = self.schema_dir / f"{name}.yaml"
        if not path.exists():
            path = self.schema_dir / f"{name}.yml"
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not data:
            return None
        return OntologySchema(**data)
