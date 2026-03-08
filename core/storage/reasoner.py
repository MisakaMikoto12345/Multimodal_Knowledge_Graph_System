"""Graph reasoning engine — rule-based inference and path reasoning on Neo4j."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class InferenceRule(BaseModel):
    """A rule for inferring new relationships from existing patterns."""
    name: str
    description: str = ""
    pattern_cypher: str
    inference_type: str  # transitive | symmetric | inverse | custom
    target_relationship: str = ""
    enabled: bool = True


class InferenceResult(BaseModel):
    """Result of applying an inference rule."""
    rule_name: str
    inferred_edges: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0


_BUILTIN_RULES: list[InferenceRule] = [
    InferenceRule(
        name="transitive_membership",
        description="If A is member of B, and B is member of C, then A is indirectly connected to C",
        pattern_cypher="""
            MATCH (a:Entity)-[r1:RELATES_TO]->(b:Entity)-[r2:RELATES_TO]->(c:Entity)
            WHERE r1.name CONTAINS '属于' AND r2.name CONTAINS '属于'
            AND NOT (a)-[:RELATES_TO]->(c)
            RETURN a.uuid AS source, a.name AS source_name,
                   c.uuid AS target, c.name AS target_name,
                   'transitive_membership' AS rule
            LIMIT 100
        """,
        inference_type="transitive",
        target_relationship="间接属于",
    ),
    InferenceRule(
        name="symmetric_collaboration",
        description="If A collaborates with B, then B collaborates with A",
        pattern_cypher="""
            MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity)
            WHERE (r.name CONTAINS '合作' OR r.name CONTAINS '协作' OR r.name CONTAINS 'collaborat')
            AND NOT (b)-[:RELATES_TO {name: r.name}]->(a)
            RETURN a.uuid AS source, a.name AS source_name,
                   b.uuid AS target, b.name AS target_name,
                   r.name AS rel_name, 'symmetric' AS rule
            LIMIT 100
        """,
        inference_type="symmetric",
    ),
    InferenceRule(
        name="inverse_employment",
        description="If Person works at Company, then Company employs Person",
        pattern_cypher="""
            MATCH (p:Entity)-[r:RELATES_TO]->(c:Entity)
            WHERE (r.name CONTAINS '工作' OR r.name CONTAINS '就职' OR r.name CONTAINS 'works')
            AND NOT (c)-[:RELATES_TO]->(p)
            RETURN p.uuid AS source, p.name AS source_name,
                   c.uuid AS target, c.name AS target_name,
                   'inverse_employment' AS rule
            LIMIT 100
        """,
        inference_type="inverse",
        target_relationship="雇佣",
    ),
]


class GraphReasoner:
    """Rule-based reasoning engine over the knowledge graph."""

    def __init__(self, graphiti):
        self.graphiti = graphiti
        self.rules: list[InferenceRule] = list(_BUILTIN_RULES)

    def add_rule(self, rule: InferenceRule) -> None:
        self.rules.append(rule)

    def remove_rule(self, name: str) -> bool:
        before = len(self.rules)
        self.rules = [r for r in self.rules if r.name != name]
        return len(self.rules) < before

    async def run_inference(
        self,
        rule_names: list[str] | None = None,
        dry_run: bool = True,
    ) -> list[InferenceResult]:
        """Run inference rules and optionally create inferred edges."""
        results = []
        for rule in self.rules:
            if not rule.enabled:
                continue
            if rule_names and rule.name not in rule_names:
                continue
            result = await self._apply_rule(rule, dry_run=dry_run)
            results.append(result)
        return results

    async def find_paths(
        self,
        source_name: str,
        target_name: str,
        max_depth: int = 4,
    ) -> list[list[dict[str, Any]]]:
        """Find all paths between two entities up to max_depth."""
        driver = self.graphiti.driver
        records, _, _ = await driver.execute_query(
            """
            MATCH (a:Entity), (b:Entity)
            WHERE toLower(a.name) CONTAINS toLower($source) AND toLower(b.name) CONTAINS toLower($target)
            WITH a, b LIMIT 1
            MATCH path = shortestPath((a)-[:RELATES_TO*1..""" + str(max_depth) + """]->(b))
            RETURN [n IN nodes(path) | {uuid: n.uuid, name: n.name}] AS path_nodes,
                   [r IN relationships(path) | {name: r.name, fact: r.fact}] AS path_edges
            LIMIT 10
            """,
            source=source_name,
            target=target_name,
            routing_="r",
        )

        paths = []
        for r in records:
            path_data = []
            nodes_list = r["path_nodes"]
            edges_list = r["path_edges"]
            for i, node in enumerate(nodes_list):
                path_data.append({"type": "node", **node})
                if i < len(edges_list):
                    path_data.append({"type": "edge", **edges_list[i]})
            paths.append(path_data)
        return paths

    async def find_common_neighbors(
        self,
        entity_name: str,
        depth: int = 1,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Find entities that share the most neighbors with the given entity."""
        driver = self.graphiti.driver
        records, _, _ = await driver.execute_query(
            """
            MATCH (a:Entity)-[:RELATES_TO]-(common)-[:RELATES_TO]-(b:Entity)
            WHERE toLower(a.name) CONTAINS toLower($name) AND a <> b
            WITH b, count(DISTINCT common) AS shared, collect(DISTINCT common.name)[..5] AS shared_names
            RETURN b.uuid AS uuid, b.name AS name, shared, shared_names
            ORDER BY shared DESC
            LIMIT $limit
            """,
            name=entity_name,
            limit=limit,
            routing_="r",
        )
        return [dict(r) for r in records]

    async def _apply_rule(self, rule: InferenceRule, dry_run: bool = True) -> InferenceResult:
        driver = self.graphiti.driver
        try:
            records, _, _ = await driver.execute_query(
                rule.pattern_cypher, routing_="r",
            )
        except Exception as e:
            logger.error("Rule '%s' failed: %s", rule.name, e)
            return InferenceResult(rule_name=rule.name)

        inferred = [dict(r) for r in records]
        result = InferenceResult(
            rule_name=rule.name,
            inferred_edges=inferred,
            count=len(inferred),
        )

        if not dry_run and inferred and rule.target_relationship:
            for item in inferred:
                try:
                    await driver.execute_query(
                        """
                        MATCH (a:Entity {uuid: $source}), (b:Entity {uuid: $target})
                        MERGE (a)-[r:RELATES_TO {name: $rel_name}]->(b)
                        ON CREATE SET r.uuid = randomUUID(),
                                      r.fact = $fact,
                                      r.group_id = a.group_id,
                                      r.created_at = datetime(),
                                      r.inferred = true
                        """,
                        source=item.get("source", ""),
                        target=item.get("target", ""),
                        rel_name=rule.target_relationship,
                        fact=f"{item.get('source_name', '')} {rule.target_relationship} {item.get('target_name', '')}",
                    )
                except Exception as e:
                    logger.warning("Failed to create inferred edge: %s", e)

        return result
