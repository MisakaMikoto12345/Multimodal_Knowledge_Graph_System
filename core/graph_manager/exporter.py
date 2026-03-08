"""Graph export — JSON / CSV formats."""

from __future__ import annotations

import csv
import io
import json
import logging

from graphiti_core import Graphiti

logger = logging.getLogger(__name__)


async def export_edges_json(graphiti: Graphiti, group_ids: list[str] | None = None) -> str:
    """Export all edges as a JSON string."""
    results = await graphiti.search("", group_ids=group_ids)
    data = []
    for r in results:
        data.append({
            "uuid": getattr(r, "uuid", ""),
            "fact": getattr(r, "fact", ""),
            "source_node": getattr(r, "source_node_uuid", ""),
            "target_node": getattr(r, "target_node_uuid", ""),
            "valid_at": str(getattr(r, "valid_at", "")),
            "invalid_at": str(getattr(r, "invalid_at", "")),
            "created_at": str(getattr(r, "created_at", "")),
        })
    return json.dumps(data, ensure_ascii=False, indent=2)


async def export_edges_csv(graphiti: Graphiti, group_ids: list[str] | None = None) -> str:
    """Export all edges as CSV text."""
    results = await graphiti.search("", group_ids=group_ids)
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["uuid", "fact", "source_node", "target_node", "valid_at", "invalid_at"],
    )
    writer.writeheader()
    for r in results:
        writer.writerow({
            "uuid": getattr(r, "uuid", ""),
            "fact": getattr(r, "fact", ""),
            "source_node": getattr(r, "source_node_uuid", ""),
            "target_node": getattr(r, "target_node_uuid", ""),
            "valid_at": str(getattr(r, "valid_at", "")),
            "invalid_at": str(getattr(r, "invalid_at", "")),
        })
    return output.getvalue()
