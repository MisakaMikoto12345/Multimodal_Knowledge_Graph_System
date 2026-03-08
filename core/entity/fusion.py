"""Data fusion — strategies for merging conflicting knowledge from multiple sources."""

from __future__ import annotations

import logging
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from graphiti_core.utils.datetime_utils import utc_now

logger = logging.getLogger(__name__)


class FusionStrategy(str, Enum):
    LATEST = "latest"
    MOST_TRUSTED = "most_trusted"
    MAJORITY_VOTE = "majority_vote"
    MANUAL = "manual"


class SourceTrust(BaseModel):
    """Trust score for a data source."""
    source_id: str
    trust_score: float = 0.5
    description: str = ""


class ConflictRecord(BaseModel):
    """Records a detected conflict between knowledge claims."""
    entity_or_edge_uuid: str
    field: str
    values: list[dict[str, Any]] = Field(default_factory=list)
    resolved_value: Any = None
    resolution_strategy: str = ""
    resolved_at: datetime | None = None
    resolved_by: str = ""


class DataFusionEngine:
    """Engine for detecting and resolving data conflicts across sources."""

    def __init__(
        self,
        default_strategy: FusionStrategy = FusionStrategy.LATEST,
        source_trust: list[SourceTrust] | None = None,
    ):
        self.default_strategy = default_strategy
        self._trust_scores: dict[str, float] = {}
        if source_trust:
            for st in source_trust:
                self._trust_scores[st.source_id] = st.trust_score

    def set_source_trust(self, source_id: str, score: float) -> None:
        self._trust_scores[source_id] = max(0.0, min(1.0, score))

    def detect_conflicts(
        self,
        claims: list[dict[str, Any]],
        key_field: str = "fact",
    ) -> list[ConflictRecord]:
        """Detect conflicting claims about the same entity/relationship.

        Each claim dict should have: subject, predicate, object, source_id, timestamp.
        """
        grouped: dict[str, list[dict[str, Any]]] = {}
        for claim in claims:
            group_key = f"{claim.get('subject', '')}|{claim.get('predicate', '')}"
            grouped.setdefault(group_key, []).append(claim)

        conflicts = []
        for gk, group_claims in grouped.items():
            objects = set()
            for c in group_claims:
                objects.add(str(c.get("object", "")))
            if len(objects) > 1:
                conflicts.append(ConflictRecord(
                    entity_or_edge_uuid=gk,
                    field=key_field,
                    values=[
                        {
                            "value": c.get("object"),
                            "source_id": c.get("source_id", ""),
                            "timestamp": str(c.get("timestamp", "")),
                        }
                        for c in group_claims
                    ],
                ))
        return conflicts

    def resolve_conflict(
        self,
        conflict: ConflictRecord,
        strategy: FusionStrategy | None = None,
    ) -> ConflictRecord:
        """Resolve a conflict using the specified strategy."""
        strat = strategy or self.default_strategy

        if strat == FusionStrategy.LATEST:
            conflict = self._resolve_latest(conflict)
        elif strat == FusionStrategy.MOST_TRUSTED:
            conflict = self._resolve_most_trusted(conflict)
        elif strat == FusionStrategy.MAJORITY_VOTE:
            conflict = self._resolve_majority(conflict)
        else:
            conflict.resolution_strategy = "manual"

        return conflict

    def resolve_all(
        self,
        conflicts: list[ConflictRecord],
        strategy: FusionStrategy | None = None,
    ) -> list[ConflictRecord]:
        return [self.resolve_conflict(c, strategy) for c in conflicts]

    def _resolve_latest(self, conflict: ConflictRecord) -> ConflictRecord:
        """Pick the value with the most recent timestamp."""
        best = None
        best_ts = ""
        for v in conflict.values:
            ts = v.get("timestamp", "")
            if ts >= best_ts:
                best_ts = ts
                best = v.get("value")
        conflict.resolved_value = best
        conflict.resolution_strategy = "latest"
        conflict.resolved_at = utc_now()
        return conflict

    def _resolve_most_trusted(self, conflict: ConflictRecord) -> ConflictRecord:
        """Pick the value from the most trusted source."""
        best = None
        best_score = -1.0
        for v in conflict.values:
            src = v.get("source_id", "")
            score = self._trust_scores.get(src, 0.5)
            if score > best_score:
                best_score = score
                best = v.get("value")
        conflict.resolved_value = best
        conflict.resolution_strategy = "most_trusted"
        conflict.resolved_at = utc_now()
        return conflict

    def _resolve_majority(self, conflict: ConflictRecord) -> ConflictRecord:
        """Pick the most commonly reported value."""
        counts: dict[str, int] = {}
        val_map: dict[str, Any] = {}
        for v in conflict.values:
            key = str(v.get("value", ""))
            counts[key] = counts.get(key, 0) + 1
            val_map[key] = v.get("value")
        if counts:
            winner = max(counts, key=lambda k: counts[k])
            conflict.resolved_value = val_map[winner]
        conflict.resolution_strategy = "majority_vote"
        conflict.resolved_at = utc_now()
        return conflict
