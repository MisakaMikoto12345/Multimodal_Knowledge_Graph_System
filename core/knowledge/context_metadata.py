"""Knowledge context metadata — confidence scores, versioning, fine-grained provenance."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from graphiti_core.utils.datetime_utils import utc_now

logger = logging.getLogger(__name__)


class ProvenanceRecord(BaseModel):
    """Fine-grained provenance for a piece of knowledge."""
    source_file: str = ""
    source_type: str = ""  # text / image / audio / video / crawl
    chunk_index: int = -1
    char_offset_start: int = -1
    char_offset_end: int = -1
    source_text: str = ""
    extraction_model: str = ""
    extracted_at: datetime = Field(default_factory=utc_now)


class ConfidenceScore(BaseModel):
    """Confidence assessment for an extracted fact or entity."""
    overall: float = 0.5
    extraction_confidence: float = 0.5
    source_reliability: float = 0.5
    temporal_freshness: float = 1.0
    corroboration_count: int = 1

    @property
    def weighted_score(self) -> float:
        return (
            self.extraction_confidence * 0.4
            + self.source_reliability * 0.3
            + self.temporal_freshness * 0.2
            + min(self.corroboration_count / 5.0, 1.0) * 0.1
        )


class KnowledgeVersion(BaseModel):
    """Version record for a knowledge item (node or edge)."""
    version: int = 1
    previous_value: dict[str, Any] = Field(default_factory=dict)
    new_value: dict[str, Any] = Field(default_factory=dict)
    changed_fields: list[str] = Field(default_factory=list)
    changed_at: datetime = Field(default_factory=utc_now)
    changed_by: str = ""
    change_source: str = ""


class KnowledgeContextManager:
    """Manages confidence, provenance, and versioning for knowledge items."""

    def __init__(self, graphiti=None):
        self.graphiti = graphiti

    async def set_confidence(
        self, uuid: str, confidence: ConfidenceScore, item_type: str = "edge",
    ) -> None:
        """Store confidence score for an entity or edge in Neo4j."""
        if self.graphiti is None:
            return
        driver = self.graphiti.driver
        conf_json = confidence.model_dump_json()

        if item_type == "edge":
            await driver.execute_query(
                """
                MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid}]->(m:Entity)
                SET e.confidence = $confidence,
                    e.confidence_score = $score
                """,
                uuid=uuid,
                confidence=conf_json,
                score=confidence.weighted_score,
            )
        else:
            await driver.execute_query(
                """
                MATCH (n:Entity {uuid: $uuid})
                SET n.confidence = $confidence,
                    n.confidence_score = $score
                """,
                uuid=uuid,
                confidence=conf_json,
                score=confidence.weighted_score,
            )

    async def add_provenance(
        self, uuid: str, provenance: ProvenanceRecord, item_type: str = "edge",
    ) -> None:
        """Attach provenance metadata to a knowledge item."""
        if self.graphiti is None:
            return
        driver = self.graphiti.driver
        prov_json = provenance.model_dump_json()

        if item_type == "edge":
            await driver.execute_query(
                """
                MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid}]->(m:Entity)
                SET e.provenance = coalesce(e.provenance, '[]')
                WITH e, e.provenance AS existing
                SET e.provenance = $prov_json
                """,
                uuid=uuid,
                prov_json=prov_json,
            )
        else:
            await driver.execute_query(
                """
                MATCH (n:Entity {uuid: $uuid})
                SET n.provenance = $prov_json
                """,
                uuid=uuid,
                prov_json=prov_json,
            )

    async def record_version(
        self, uuid: str, version: KnowledgeVersion, item_type: str = "edge",
    ) -> None:
        """Record a version change for a knowledge item."""
        if self.graphiti is None:
            return
        driver = self.graphiti.driver
        version_json = version.model_dump_json()

        await driver.execute_query(
            """
            MERGE (v:KnowledgeVersion {item_uuid: $uuid, version: $version_num})
            SET v.data = $version_json,
                v.changed_at = datetime($changed_at),
                v.item_type = $item_type
            """,
            uuid=uuid,
            version_num=version.version,
            version_json=version_json,
            changed_at=version.changed_at.isoformat(),
            item_type=item_type,
        )

    async def get_version_history(self, uuid: str) -> list[dict[str, Any]]:
        """Retrieve the full version history for a knowledge item."""
        if self.graphiti is None:
            return []
        driver = self.graphiti.driver
        records, _, _ = await driver.execute_query(
            """
            MATCH (v:KnowledgeVersion {item_uuid: $uuid})
            RETURN v.version AS version, v.data AS data, v.changed_at AS changed_at
            ORDER BY v.version DESC
            """,
            uuid=uuid,
            routing_="r",
        )
        results = []
        for r in records:
            try:
                data = json.loads(r["data"]) if isinstance(r["data"], str) else r["data"]
            except (json.JSONDecodeError, TypeError):
                data = {}
            results.append({
                "version": r["version"],
                "data": data,
                "changed_at": str(r.get("changed_at", "")),
            })
        return results
