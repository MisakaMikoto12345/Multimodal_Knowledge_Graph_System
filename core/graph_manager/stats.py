"""Graph statistics — node/edge/community counts."""

from __future__ import annotations

import logging

from graphiti_core import Graphiti

logger = logging.getLogger(__name__)


async def get_graph_stats(graphiti: Graphiti) -> dict:
    """Query Neo4j for basic graph statistics."""
    driver = graphiti.driver

    try:
        node_count = await driver.execute_query(
            "MATCH (n:Entity) RETURN count(n) AS cnt"
        )
        edge_count = await driver.execute_query(
            "MATCH ()-[r:RELATES_TO]->() RETURN count(r) AS cnt"
        )
        episode_count = await driver.execute_query(
            "MATCH (e:Episodic) RETURN count(e) AS cnt"
        )
        community_count = await driver.execute_query(
            "MATCH (c:Community) RETURN count(c) AS cnt"
        )

        def _extract(result):
            # execute_query returns (records, summary, keys) tuple
            records = result
            if isinstance(result, tuple):
                records = result[0]
            if records and len(records) > 0:
                row = records[0]
                if isinstance(row, dict):
                    return row.get("cnt", 0)
                if hasattr(row, "get"):
                    return row.get("cnt", 0)
                if hasattr(row, "__getitem__"):
                    try:
                        return row["cnt"]
                    except (KeyError, TypeError):
                        return row[0]
            return 0

        return {
            "nodes": _extract(node_count),
            "edges": _extract(edge_count),
            "episodes": _extract(episode_count),
            "communities": _extract(community_count),
        }
    except Exception as e:
        logger.warning("Failed to get graph stats: %s", e)
        return {"nodes": 0, "edges": 0, "episodes": 0, "communities": 0}
