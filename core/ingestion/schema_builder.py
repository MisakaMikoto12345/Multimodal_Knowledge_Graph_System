"""Dynamically build Pydantic entity/edge models from natural-language descriptions.

Uses the entity/edge type names extracted by InstructionParser and turns them
into concrete Pydantic classes that Graphiti's ``add_episode`` accepts via
its ``entity_types`` / ``edge_types`` parameters.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, Field, create_model

logger = logging.getLogger(__name__)

_SCHEMA_SYSTEM = """\
You are a schema designer for a knowledge graph.
Given a list of entity type names AND an optional natural-language description,
generate a JSON object whose keys are type names and whose values are objects
mapping field names → field type strings.

Allowed field types: "str", "int", "float", "bool", "datetime", "str | None".
Always include a "name" field of type "str".

Example output for input ["Person", "Organization"]:
{
  "Person": {"name": "str", "title": "str | None", "affiliation": "str | None"},
  "Organization": {"name": "str", "org_type": "str | None", "location": "str | None"}
}
"""

_TYPE_MAP: dict[str, type] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
}


def _resolve_type(type_str: str) -> Any:
    type_str = type_str.strip()
    if type_str.endswith("| None"):
        base = type_str.replace("| None", "").strip()
        return _TYPE_MAP.get(base, str) | None  # type: ignore[operator]
    return _TYPE_MAP.get(type_str, str)


def build_models_from_spec(spec: dict[str, dict[str, str]]) -> list[type[BaseModel]]:
    """Build Pydantic models from a {TypeName: {field: type_str}} spec."""
    models: list[type[BaseModel]] = []
    for type_name, fields in spec.items():
        field_defs: dict[str, Any] = {}
        for fname, ftype_str in fields.items():
            py_type = _resolve_type(ftype_str)
            if "None" in ftype_str:
                field_defs[fname] = (py_type, Field(default=None))
            else:
                field_defs[fname] = (py_type, ...)
        model = create_model(type_name, **field_defs)  # type: ignore[call-overload]
        models.append(model)
    return models


async def build_entity_models(
    client: AsyncOpenAI,
    type_names: list[str],
    description: str | None = None,
    model: str = "gpt-4.1-mini",
) -> list[type[BaseModel]]:
    """Ask LLM to design fields, then create Pydantic models."""
    if not type_names:
        return []

    user_msg = f"Entity types: {type_names}"
    if description:
        user_msg += f"\nContext: {description}"

    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SCHEMA_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=800,
        response_format={"type": "json_object"},
    )

    raw = resp.choices[0].message.content or "{}"
    try:
        spec = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("LLM returned invalid JSON for schema, using defaults")
        spec = {name: {"name": "str"} for name in type_names}

    return build_models_from_spec(spec)


async def build_edge_models(
    client: AsyncOpenAI,
    type_names: list[str],
    description: str | None = None,
    model: str = "gpt-4.1-mini",
) -> list[type[BaseModel]]:
    """Same flow as entities but for edge / relationship types."""
    if not type_names:
        return []

    system = _SCHEMA_SYSTEM.replace("entity type", "relationship type")
    user_msg = f"Relationship types: {type_names}"
    if description:
        user_msg += f"\nContext: {description}"

    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=800,
        response_format={"type": "json_object"},
    )

    raw = resp.choices[0].message.content or "{}"
    try:
        spec = json.loads(raw)
    except json.JSONDecodeError:
        spec = {name: {"name": "str"} for name in type_names}

    return build_models_from_spec(spec)
