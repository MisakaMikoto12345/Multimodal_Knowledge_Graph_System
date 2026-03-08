"""Auto-expiration — TTL-based and rule-based knowledge expiration policies."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ExpirationPolicy(BaseModel):
    """Policy for automatic knowledge expiration."""
    name: str
    description: str = ""
    ttl_days: int = 365
    entity_types: list[str] = Field(default_factory=list)
    edge_types: list[str] = Field(default_factory=list)
    group_ids: list[str] = Field(default_factory=list)
    enabled: bool = True


class ExpirationResult(BaseModel):
    """Result of running an expiration sweep."""
    policy_name: str
    edges_expired: int = 0
    edges_checked: int = 0
    run_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ExpirationManager:
    """Manages automatic expiration of stale knowledge."""

    def __init__(self, graphiti):
        self.graphiti = graphiti
        self.policies: list[ExpirationPolicy] = [
            ExpirationPolicy(
                name="default",
                description="Expire edges older than 365 days without updates",
                ttl_days=365,
            ),
        ]

    def add_policy(self, policy: ExpirationPolicy) -> None:
        self.policies = [p for p in self.policies if p.name != policy.name]
        self.policies.append(policy)

    def remove_policy(self, name: str) -> bool:
        before = len(self.policies)
        self.policies = [p for p in self.policies if p.name != name]
        return len(self.policies) < before

    async def run_expiration(
        self,
        policy_names: list[str] | None = None,
        dry_run: bool = True,
    ) -> list[ExpirationResult]:
        """Run expiration policies. In dry_run mode, only count affected edges."""
        results = []
        for policy in self.policies:
            if not policy.enabled:
                continue
            if policy_names and policy.name not in policy_names:
                continue
            result = await self._apply_policy(policy, dry_run=dry_run)
            results.append(result)
        return results

    async def _apply_policy(self, policy: ExpirationPolicy, dry_run: bool) -> ExpirationResult:
        driver = self.graphiti.driver
        cutoff = datetime.now(timezone.utc) - timedelta(days=policy.ttl_days)

        conditions = [
            "e.expired_at IS NULL",
            "e.created_at < datetime($cutoff)",
        ]
        params: dict[str, Any] = {"cutoff": cutoff.isoformat()}

        if policy.group_ids:
            conditions.append("e.group_id IN $group_ids")
            params["group_ids"] = policy.group_ids
        if policy.edge_types:
            conditions.append("e.name IN $edge_types")
            params["edge_types"] = policy.edge_types

        where_clause = " AND ".join(conditions)

        count_q = f"""
            MATCH (a:Entity)-[e:RELATES_TO]->(b:Entity)
            WHERE {where_clause}
            RETURN count(e) AS cnt
        """

        records, _, _ = await driver.execute_query(count_q, **params, routing_="r")
        checked = records[0]["cnt"] if records else 0

        expired = 0
        if not dry_run and checked > 0:
            update_q = f"""
                MATCH (a:Entity)-[e:RELATES_TO]->(b:Entity)
                WHERE {where_clause}
                SET e.expired_at = datetime()
                RETURN count(e) AS cnt
            """
            records, _, _ = await driver.execute_query(update_q, **params)
            expired = records[0]["cnt"] if records else 0

        return ExpirationResult(
            policy_name=policy.name,
            edges_checked=checked,
            edges_expired=expired if not dry_run else 0,
        )

    async def cleanup_expired(self, days_past_expiry: int = 90) -> int:
        """Permanently delete edges that have been expired for a long time."""
        driver = self.graphiti.driver
        cutoff = datetime.now(timezone.utc) - timedelta(days=days_past_expiry)

        records, _, _ = await driver.execute_query(
            """
            MATCH (a:Entity)-[e:RELATES_TO]->(b:Entity)
            WHERE e.expired_at IS NOT NULL AND e.expired_at < datetime($cutoff)
            DELETE e
            RETURN count(e) AS cnt
            """,
            cutoff=cutoff.isoformat(),
        )
        return records[0]["cnt"] if records else 0
