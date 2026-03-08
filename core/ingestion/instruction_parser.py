"""Parses natural-language user instructions into structured ingestion parameters."""

from __future__ import annotations

import json
import logging

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are an instruction parser for a knowledge graph system.
Given a user instruction, extract the following structured information:

- action: one of "ingest", "delete", "update", "query"
- entity_types: list of entity type names the user wants to track (e.g. ["Person", "Organization"])
- edge_types: list of relationship type names (e.g. ["WorksAt", "Supervises"])
- extraction_instructions: custom instructions for the LLM extraction step
- group_id: a short slug for the knowledge domain (e.g. "project-x", "cs-research")
- source_description: how to describe the data source

Return valid JSON matching the schema exactly. If a field is unknown, use null.
"""


class ParsedInstruction(BaseModel):
    action: str = "ingest"
    entity_types: list[str] = Field(default_factory=list)
    edge_types: list[str] = Field(default_factory=list)
    extraction_instructions: str | None = None
    group_id: str | None = None
    source_description: str | None = None


async def parse_instruction(
    client: AsyncOpenAI,
    instruction: str,
    model: str = "gpt-4.1-mini",
) -> ParsedInstruction:
    """Use an LLM to convert a natural-language instruction into parameters."""
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ],
        temperature=0.0,
        max_tokens=500,
        response_format={"type": "json_object"},
    )

    raw = resp.choices[0].message.content or "{}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Failed to parse LLM response as JSON, using defaults")
        data = {}

    return ParsedInstruction(**{k: v for k, v in data.items() if v is not None})
