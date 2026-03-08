"""Knowledge change log — records every mutation to the graph for audit and replay."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from graphiti_core.utils.datetime_utils import utc_now

logger = logging.getLogger(__name__)


class ChangeAction(str, Enum):
    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"
    MERGE = "merge"
    EXPIRE = "expire"
    INFER = "infer"


class ChangeLogEntry(BaseModel):
    """A single change log entry."""
    action: ChangeAction
    item_type: str  # node | edge | episode
    item_uuid: str
    item_name: str = ""
    group_id: str = ""
    old_value: dict[str, Any] = Field(default_factory=dict)
    new_value: dict[str, Any] = Field(default_factory=dict)
    source: str = ""
    user: str = "system"
    timestamp: datetime = Field(default_factory=utc_now)


class ChangeLogger:
    """Persists change logs to Neo4j for audit trail."""

    def __init__(self, graphiti):
        self.graphiti = graphiti

    async def log(self, entry: ChangeLogEntry) -> None:
        """Write a change log entry to Neo4j."""
        driver = self.graphiti.driver
        await driver.execute_query(
            """
            CREATE (c:ChangeLog {
                uuid: randomUUID(),
                action: $action,
                item_type: $item_type,
                item_uuid: $item_uuid,
                item_name: $item_name,
                group_id: $group_id,
                old_value: $old_value,
                new_value: $new_value,
                source: $source,
                user: $user,
                timestamp: datetime($timestamp)
            })
            """,
            action=entry.action.value,
            item_type=entry.item_type,
            item_uuid=entry.item_uuid,
            item_name=entry.item_name,
            group_id=entry.group_id,
            old_value=json.dumps(entry.old_value, default=str),
            new_value=json.dumps(entry.new_value, default=str),
            source=entry.source,
            user=entry.user,
            timestamp=entry.timestamp.isoformat(),
        )

    async def get_history(
        self,
        item_uuid: str | None = None,
        group_id: str | None = None,
        action: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query change log entries with optional filters."""
        driver = self.graphiti.driver

        conditions = []
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if item_uuid:
            conditions.append("c.item_uuid = $item_uuid")
            params["item_uuid"] = item_uuid
        if group_id:
            conditions.append("c.group_id = $group_id")
            params["group_id"] = group_id
        if action:
            conditions.append("c.action = $action")
            params["action"] = action

        where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""

        records, _, _ = await driver.execute_query(
            f"""
            MATCH (c:ChangeLog)
            {where_clause}
            RETURN c.action AS action, c.item_type AS item_type,
                   c.item_uuid AS item_uuid, c.item_name AS item_name,
                   c.group_id AS group_id,
                   c.old_value AS old_value, c.new_value AS new_value,
                   c.source AS source, c.user AS user,
                   c.timestamp AS timestamp
            ORDER BY c.timestamp DESC
            SKIP $offset LIMIT $limit
            """,
            **params,
            routing_="r",
        )

        results = []
        for r in records:
            entry = dict(r)
            for field in ("old_value", "new_value"):
                if isinstance(entry.get(field), str):
                    try:
                        entry[field] = json.loads(entry[field])
                    except (json.JSONDecodeError, TypeError):
                        pass
            entry["timestamp"] = str(entry.get("timestamp", ""))
            results.append(entry)
        return results

    async def get_stats(self) -> dict[str, Any]:
        """Return summary statistics of the change log."""
        driver = self.graphiti.driver
        records, _, _ = await driver.execute_query(
            """
            MATCH (c:ChangeLog)
            RETURN c.action AS action, count(*) AS cnt
            ORDER BY cnt DESC
            """,
            routing_="r",
        )
        total = 0
        by_action = {}
        for r in records:
            by_action[r["action"]] = r["cnt"]
            total += r["cnt"]
        return {"total": total, "by_action": by_action}
