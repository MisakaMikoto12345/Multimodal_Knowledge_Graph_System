"""Quality checking pipeline — orphan detection, constraint violation, dirty data, consistency."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from graphiti_core.utils.datetime_utils import utc_now

logger = logging.getLogger(__name__)


class QualityIssue(BaseModel):
    """A single quality issue detected in the graph."""
    issue_type: str  # orphan_node | constraint_violation | duplicate | dirty_data | missing_field
    severity: str = "warning"  # info | warning | error
    entity_uuid: str = ""
    entity_name: str = ""
    description: str = ""
    suggestion: str = ""
    detected_at: datetime = Field(default_factory=utc_now)


class QualityReport(BaseModel):
    """Aggregated quality report for the knowledge graph."""
    generated_at: datetime = Field(default_factory=utc_now)
    total_nodes: int = 0
    total_edges: int = 0
    total_episodes: int = 0
    issues: list[QualityIssue] = Field(default_factory=list)
    score: float = 1.0  # 0.0 ~ 1.0

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")

    @property
    def info_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "info")

    def summary(self) -> dict[str, Any]:
        by_type: dict[str, int] = {}
        for issue in self.issues:
            by_type[issue.issue_type] = by_type.get(issue.issue_type, 0) + 1
        return {
            "generated_at": self.generated_at.isoformat(),
            "total_nodes": self.total_nodes,
            "total_edges": self.total_edges,
            "total_episodes": self.total_episodes,
            "quality_score": round(self.score, 3),
            "issues_total": len(self.issues),
            "errors": self.error_count,
            "warnings": self.warning_count,
            "info": self.info_count,
            "by_type": by_type,
        }


class QualityChecker:
    """Runs quality checks on the Neo4j knowledge graph."""

    def __init__(self, graphiti):
        self.graphiti = graphiti

    async def run_full_check(self, group_ids: list[str] | None = None) -> QualityReport:
        """Run all quality checks and return a consolidated report."""
        report = QualityReport()

        stats = await self._get_stats(group_ids)
        report.total_nodes = stats.get("nodes", 0)
        report.total_edges = stats.get("edges", 0)
        report.total_episodes = stats.get("episodes", 0)

        checks = [
            self._check_orphan_nodes(group_ids),
            self._check_empty_names(group_ids),
            self._check_missing_embeddings(group_ids),
            self._check_duplicate_names(group_ids),
            self._check_expired_edges(group_ids),
            self._check_self_loops(group_ids),
            self._check_missing_summaries(group_ids),
        ]

        import asyncio
        results = await asyncio.gather(*checks, return_exceptions=True)
        for result in results:
            if isinstance(result, list):
                report.issues.extend(result)
            elif isinstance(result, Exception):
                logger.error("Quality check failed: %s", result)

        total_items = max(report.total_nodes + report.total_edges, 1)
        penalty = (report.error_count * 0.05 + report.warning_count * 0.01)
        report.score = max(0.0, 1.0 - penalty / total_items * 10)

        return report

    async def _get_stats(self, group_ids: list[str] | None) -> dict[str, int]:
        driver = self.graphiti.driver
        gid_filter = "WHERE n.group_id IN $group_ids" if group_ids else ""
        gid_params: dict[str, Any] = {"group_ids": group_ids} if group_ids else {}

        nodes_q = f"MATCH (n:Entity) {gid_filter} RETURN count(n) AS cnt"
        edges_q = f"""
            MATCH (a:Entity)-[e:RELATES_TO]->(b:Entity)
            {"WHERE e.group_id IN $group_ids" if group_ids else ""}
            RETURN count(e) AS cnt
        """
        episodes_q = f"MATCH (n:Episodic) {gid_filter} RETURN count(n) AS cnt"

        nr, _, _ = await driver.execute_query(nodes_q, **gid_params, routing_="r")
        er, _, _ = await driver.execute_query(edges_q, **gid_params, routing_="r")
        epr, _, _ = await driver.execute_query(episodes_q, **gid_params, routing_="r")

        return {
            "nodes": nr[0]["cnt"] if nr else 0,
            "edges": er[0]["cnt"] if er else 0,
            "episodes": epr[0]["cnt"] if epr else 0,
        }

    async def _check_orphan_nodes(self, group_ids: list[str] | None) -> list[QualityIssue]:
        """Find entity nodes with no relationships."""
        driver = self.graphiti.driver
        gid_clause = "AND n.group_id IN $group_ids" if group_ids else ""
        params: dict[str, Any] = {"group_ids": group_ids} if group_ids else {}

        records, _, _ = await driver.execute_query(
            f"""
            MATCH (n:Entity)
            WHERE NOT (n)-[:RELATES_TO]-() AND NOT (n)<-[:MENTIONS]-()
            {gid_clause}
            RETURN n.uuid AS uuid, n.name AS name
            LIMIT 200
            """,
            **params,
            routing_="r",
        )

        return [
            QualityIssue(
                issue_type="orphan_node",
                severity="warning",
                entity_uuid=r["uuid"],
                entity_name=r.get("name", ""),
                description=f"Entity '{r.get('name', '')}' has no relationships",
                suggestion="Consider connecting or removing this isolated entity",
            )
            for r in records
        ]

    async def _check_empty_names(self, group_ids: list[str] | None) -> list[QualityIssue]:
        driver = self.graphiti.driver
        gid_clause = "AND n.group_id IN $group_ids" if group_ids else ""
        params: dict[str, Any] = {"group_ids": group_ids} if group_ids else {}

        records, _, _ = await driver.execute_query(
            f"""
            MATCH (n:Entity)
            WHERE (n.name IS NULL OR trim(n.name) = '')
            {gid_clause}
            RETURN n.uuid AS uuid
            LIMIT 100
            """,
            **params,
            routing_="r",
        )

        return [
            QualityIssue(
                issue_type="missing_field",
                severity="error",
                entity_uuid=r["uuid"],
                description="Entity has empty or null name",
                suggestion="Delete or assign a name to this entity",
            )
            for r in records
        ]

    async def _check_missing_embeddings(self, group_ids: list[str] | None) -> list[QualityIssue]:
        driver = self.graphiti.driver
        gid_clause = "AND n.group_id IN $group_ids" if group_ids else ""
        params: dict[str, Any] = {"group_ids": group_ids} if group_ids else {}

        records, _, _ = await driver.execute_query(
            f"""
            MATCH (n:Entity)
            WHERE n.name_embedding IS NULL
            {gid_clause}
            RETURN n.uuid AS uuid, n.name AS name
            LIMIT 100
            """,
            **params,
            routing_="r",
        )

        return [
            QualityIssue(
                issue_type="missing_field",
                severity="warning",
                entity_uuid=r["uuid"],
                entity_name=r.get("name", ""),
                description=f"Entity '{r.get('name', '')}' has no name embedding",
                suggestion="Re-run embedding generation for this entity",
            )
            for r in records
        ]

    async def _check_duplicate_names(self, group_ids: list[str] | None) -> list[QualityIssue]:
        driver = self.graphiti.driver
        gid_clause = "AND n.group_id IN $group_ids" if group_ids else ""
        params: dict[str, Any] = {"group_ids": group_ids} if group_ids else {}

        records, _, _ = await driver.execute_query(
            f"""
            MATCH (n:Entity)
            WHERE n.name IS NOT NULL
            {gid_clause}
            WITH toLower(trim(n.name)) AS norm_name, collect(n.uuid) AS uuids, count(*) AS cnt
            WHERE cnt > 1
            RETURN norm_name, uuids, cnt
            ORDER BY cnt DESC
            LIMIT 50
            """,
            **params,
            routing_="r",
        )

        issues = []
        for r in records:
            issues.append(QualityIssue(
                issue_type="duplicate",
                severity="warning",
                entity_name=r["norm_name"],
                description=f"Duplicate entity name '{r['norm_name']}' found {r['cnt']} times",
                suggestion=f"Consider merging UUIDs: {r['uuids'][:5]}",
            ))
        return issues

    async def _check_expired_edges(self, group_ids: list[str] | None) -> list[QualityIssue]:
        driver = self.graphiti.driver
        gid_clause = "AND e.group_id IN $group_ids" if group_ids else ""
        params: dict[str, Any] = {"group_ids": group_ids} if group_ids else {}

        records, _, _ = await driver.execute_query(
            f"""
            MATCH (a:Entity)-[e:RELATES_TO]->(b:Entity)
            WHERE e.expired_at IS NOT NULL AND e.expired_at < datetime()
            {gid_clause}
            RETURN e.uuid AS uuid, e.fact AS fact, e.expired_at AS expired_at
            LIMIT 100
            """,
            **params,
            routing_="r",
        )

        return [
            QualityIssue(
                issue_type="dirty_data",
                severity="info",
                entity_uuid=r["uuid"],
                description=f"Expired edge: {r.get('fact', '')[:100]}",
                suggestion="Consider archiving or removing expired edges",
            )
            for r in records
        ]

    async def _check_self_loops(self, group_ids: list[str] | None) -> list[QualityIssue]:
        driver = self.graphiti.driver
        gid_clause = "AND e.group_id IN $group_ids" if group_ids else ""
        params: dict[str, Any] = {"group_ids": group_ids} if group_ids else {}

        records, _, _ = await driver.execute_query(
            f"""
            MATCH (a:Entity)-[e:RELATES_TO]->(a)
            {"WHERE e.group_id IN $group_ids" if group_ids else ""}
            RETURN e.uuid AS uuid, a.name AS name, e.fact AS fact
            LIMIT 50
            """,
            **params,
            routing_="r",
        )

        return [
            QualityIssue(
                issue_type="dirty_data",
                severity="warning",
                entity_uuid=r["uuid"],
                entity_name=r.get("name", ""),
                description=f"Self-loop on entity '{r.get('name', '')}': {r.get('fact', '')[:80]}",
                suggestion="Self-referential relationships are usually errors",
            )
            for r in records
        ]

    async def _check_missing_summaries(self, group_ids: list[str] | None) -> list[QualityIssue]:
        driver = self.graphiti.driver
        gid_clause = "AND n.group_id IN $group_ids" if group_ids else ""
        params: dict[str, Any] = {"group_ids": group_ids} if group_ids else {}

        records, _, _ = await driver.execute_query(
            f"""
            MATCH (n:Entity)
            WHERE (n.summary IS NULL OR trim(n.summary) = '')
            {gid_clause}
            RETURN n.uuid AS uuid, n.name AS name
            LIMIT 100
            """,
            **params,
            routing_="r",
        )

        return [
            QualityIssue(
                issue_type="missing_field",
                severity="info",
                entity_uuid=r["uuid"],
                entity_name=r.get("name", ""),
                description=f"Entity '{r.get('name', '')}' has no summary",
                suggestion="Generate summary from connected edges",
            )
            for r in records
        ]

    async def fix_orphan_nodes(self, group_ids: list[str] | None = None, dry_run: bool = True) -> int:
        """Delete orphan nodes. Returns count of affected nodes."""
        driver = self.graphiti.driver
        gid_clause = "AND n.group_id IN $group_ids" if group_ids else ""
        params: dict[str, Any] = {"group_ids": group_ids} if group_ids else {}

        if dry_run:
            records, _, _ = await driver.execute_query(
                f"""
                MATCH (n:Entity)
                WHERE NOT (n)-[:RELATES_TO]-() AND NOT (n)<-[:MENTIONS]-()
                {gid_clause}
                RETURN count(n) AS cnt
                """,
                **params,
                routing_="r",
            )
            return records[0]["cnt"] if records else 0

        records, _, _ = await driver.execute_query(
            f"""
            MATCH (n:Entity)
            WHERE NOT (n)-[:RELATES_TO]-() AND NOT (n)<-[:MENTIONS]-()
            {gid_clause}
            DETACH DELETE n
            RETURN count(n) AS cnt
            """,
            **params,
        )
        return records[0]["cnt"] if records else 0

    async def fix_missing_summaries(self, group_ids: list[str] | None = None, dry_run: bool = True) -> int:
        """Generate simple summaries for entities that do not have one."""
        driver = self.graphiti.driver
        gid_clause = "AND n.group_id IN $group_ids" if group_ids else ""
        params: dict[str, Any] = {"group_ids": group_ids} if group_ids else {}

        if dry_run:
            records, _, _ = await driver.execute_query(
                f"""
                MATCH (n:Entity)
                WHERE (n.summary IS NULL OR trim(n.summary) = '')
                {gid_clause}
                RETURN count(n) AS cnt
                """,
                **params,
                routing_="r",
            )
            return records[0]["cnt"] if records else 0

        records, _, _ = await driver.execute_query(
            f"""
            MATCH (n:Entity)
            WHERE (n.summary IS NULL OR trim(n.summary) = '')
            {gid_clause}
            OPTIONAL MATCH (n)-[e:RELATES_TO]-(m:Entity)
            WITH n, collect(coalesce(e.fact, ''))[..3] AS facts
            WITH n,
                 CASE
                   WHEN size([f IN facts WHERE trim(f) <> '']) > 0
                   THEN 'Auto summary: ' + reduce(txt = '', f IN [x IN facts WHERE trim(x) <> ''] | txt + CASE WHEN txt = '' THEN '' ELSE '；' END + f)
                   ELSE 'Auto summary: 无可用关系事实，待补充。'
                 END AS generated_summary
            SET n.summary = generated_summary,
                n.summary_auto_generated = true,
                n.summary_updated_at = datetime()
            RETURN count(n) AS cnt
            """,
            **params,
        )
        return records[0]["cnt"] if records else 0
