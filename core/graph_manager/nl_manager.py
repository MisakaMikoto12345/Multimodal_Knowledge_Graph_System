"""NLGraphManager — natural-language driven graph CRUD operations."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from pydantic import BaseModel, Field
from graphiti_core import Graphiti

logger = logging.getLogger(__name__)

_NL_SYSTEM = """\
You are a knowledge graph management assistant.
Given a user instruction, determine the operation:
- "delete": remove specific edges/nodes matching a description
- "update": modify properties of edges/nodes
- "merge": combine duplicate nodes
- "query": search and display matching graph elements
- "export": export graph data

Return JSON: {"operation": "...", "target_description": "what to find", "details": {...}}
"""


class GraphOperation(BaseModel):
    operation: str
    target_description: str = ""
    details: dict = Field(default_factory=dict)


class OperationResult(BaseModel):
    success: bool
    message: str
    affected_items: int = 0
    data: list[dict] = Field(default_factory=list)


class NLGraphManager:
    """Execute graph management operations described in natural language."""

    def __init__(self, graphiti: Graphiti, openai_client=None):
        self.graphiti = graphiti
        self._client = openai_client

    async def _get_client(self):
        if self._client is None:
            import httpx
            from openai import AsyncOpenAI
            from core.config import get_settings

            s = get_settings()
            http = httpx.AsyncClient(trust_env=False, timeout=120.0)
            self._client = AsyncOpenAI(
                api_key=s.openai_api_key,
                base_url=s.openai_base_url,
                http_client=http,
            )
        return self._client

    async def execute(self, instruction: str, group_ids: list[str] | None = None) -> OperationResult:
        """Parse a natural-language instruction and execute the graph operation."""
        client = await self._get_client()

        resp = await client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": _NL_SYSTEM},
                {"role": "user", "content": instruction},
            ],
            temperature=0.0,
            max_tokens=300,
            response_format={"type": "json_object"},
        )

        raw = resp.choices[0].message.content or "{}"
        try:
            parsed = GraphOperation(**json.loads(raw))
        except Exception:
            return OperationResult(success=False, message="Failed to parse instruction")

        if parsed.operation == "query":
            return await self._handle_query(parsed, group_ids)
        elif parsed.operation == "delete":
            return await self._handle_delete(parsed, group_ids)
        elif parsed.operation == "export":
            return await self._handle_export(group_ids)
        else:
            return OperationResult(
                success=False,
                message=f"Operation '{parsed.operation}' is not yet implemented",
            )

    async def _handle_query(
        self, op: GraphOperation, group_ids: list[str] | None
    ) -> OperationResult:
        results = await self.graphiti.search(
            op.target_description, group_ids=group_ids
        )
        data = [
            {
                "uuid": getattr(r, "uuid", ""),
                "fact": getattr(r, "fact", str(r)),
                "valid_at": str(getattr(r, "valid_at", "")),
            }
            for r in results
        ]
        return OperationResult(
            success=True,
            message=f"Found {len(data)} matching results",
            affected_items=len(data),
            data=data,
        )

    async def _handle_delete(
        self, op: GraphOperation, group_ids: list[str] | None
    ) -> OperationResult:
        results = await self.graphiti.search(
            op.target_description, group_ids=group_ids
        )
        if not results:
            return OperationResult(success=True, message="No matching items found to delete")

        deleted = 0
        for edge in results:
            try:
                await edge.delete(self.graphiti.driver)
                deleted += 1
            except Exception as e:
                logger.warning("Failed to delete edge %s: %s", getattr(edge, "uuid", ""), e)

        return OperationResult(
            success=True,
            message=f"Deleted {deleted} edges",
            affected_items=deleted,
        )

    async def _handle_export(self, group_ids: list[str] | None) -> OperationResult:
        """Export basic graph statistics."""
        from .stats import get_graph_stats

        stats = await get_graph_stats(self.graphiti)
        return OperationResult(
            success=True,
            message="Graph exported",
            data=[stats],
        )
