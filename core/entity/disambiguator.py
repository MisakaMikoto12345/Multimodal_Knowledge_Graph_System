"""Enhanced entity disambiguation — cross-language, context-aware, with external KB linking."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import numpy as np
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

_DISAMBIG_SYSTEM = """\
You are an entity disambiguation expert. Given an entity mention and its context,
determine:
1. Whether it matches any candidate entities (return the index, or -1 for new entity)
2. A list of multilingual aliases for this entity
3. A disambiguation note explaining your reasoning
4. An optional external knowledge base ID (e.g. Wikidata QID) if recognizable

Return JSON:
{
  "match_index": -1,
  "aliases": ["alias1", "alias2"],
  "disambiguation_note": "...",
  "external_id": "Q12345",
  "external_source": "wikidata",
  "entity_type_hint": "Person"
}
"""

_CROSS_LANG_SYSTEM = """\
You are a multilingual entity resolver. Given an entity name, generate its equivalents
in other languages and common aliases/abbreviations. Return JSON:
{
  "canonical_name": "...",
  "aliases": {"zh": [...], "en": [...], "ja": [...], "other": [...]},
  "description": "brief one-line description"
}
"""


class EntityDisambiguator:
    """Enhanced entity disambiguation with multilingual and context awareness."""

    def __init__(self, openai_client: AsyncOpenAI | None = None, model: str = "gpt-4.1-mini"):
        self._client = openai_client
        self._model = model

    async def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            import httpx
            from core.config import get_settings
            s = get_settings()
            http = httpx.AsyncClient(trust_env=False, timeout=120.0)
            self._client = AsyncOpenAI(
                api_key=s.openai_api_key, base_url=s.openai_base_url, http_client=http,
            )
        return self._client

    async def disambiguate(
        self,
        mention: str,
        context: str,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Disambiguate an entity mention against candidate entities.

        Returns dict with match_index, aliases, disambiguation_note,
        external_id, external_source, entity_type_hint.
        """
        client = await self._get_client()

        candidate_desc = "\n".join(
            f"  [{i}] {c.get('name', '')} — {c.get('summary', '')[:200]}"
            for i, c in enumerate(candidates)
        ) or "  (no existing candidates)"

        user_msg = (
            f"Entity mention: \"{mention}\"\n"
            f"Context: \"{context[:800]}\"\n\n"
            f"Candidate entities:\n{candidate_desc}\n\n"
            "Which candidate matches this mention? If none, return match_index=-1."
        )

        resp = await client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _DISAMBIG_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=500,
            response_format={"type": "json_object"},
        )

        raw = resp.choices[0].message.content or "{}"
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            result = {"match_index": -1, "aliases": [], "disambiguation_note": "parse error"}

        return {
            "match_index": result.get("match_index", -1),
            "aliases": result.get("aliases", []),
            "disambiguation_note": result.get("disambiguation_note", ""),
            "external_id": result.get("external_id"),
            "external_source": result.get("external_source"),
            "entity_type_hint": result.get("entity_type_hint"),
        }

    async def generate_multilingual_aliases(self, entity_name: str) -> dict[str, Any]:
        """Generate multilingual aliases for an entity."""
        client = await self._get_client()

        resp = await client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _CROSS_LANG_SYSTEM},
                {"role": "user", "content": f"Entity: \"{entity_name}\""},
            ],
            temperature=0.0,
            max_tokens=400,
            response_format={"type": "json_object"},
        )

        raw = resp.choices[0].message.content or "{}"
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"canonical_name": entity_name, "aliases": {}, "description": ""}

    async def context_aware_disambiguate(
        self,
        mention: str,
        surrounding_text: str,
        possible_types: list[str],
    ) -> dict[str, Any]:
        """Disambiguate polysemous entities using surrounding context.

        e.g. "苹果" → Company vs. Fruit based on context.
        """
        client = await self._get_client()

        user_msg = (
            f"The mention \"{mention}\" appears in: \"{surrounding_text[:600]}\"\n\n"
            f"Possible entity types: {possible_types}\n\n"
            "Determine which entity type best fits this mention in context. "
            "Return JSON: {\"resolved_type\": \"...\", \"confidence\": 0.0-1.0, \"reasoning\": \"...\"}"
        )

        resp = await client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": "You are an entity type disambiguator."},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=300,
            response_format={"type": "json_object"},
        )

        raw = resp.choices[0].message.content or "{}"
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"resolved_type": possible_types[0] if possible_types else "Unknown",
                    "confidence": 0.0, "reasoning": ""}


class EntityAligner:
    """Cross-source / cross-group entity alignment."""

    def __init__(self, graphiti, openai_client: AsyncOpenAI | None = None, model: str = "gpt-4.1-mini"):
        self.graphiti = graphiti
        self._client = openai_client
        self._model = model
        self._disambiguator = EntityDisambiguator(openai_client, model)

    async def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            import httpx
            from core.config import get_settings
            s = get_settings()
            http = httpx.AsyncClient(trust_env=False, timeout=120.0)
            self._client = AsyncOpenAI(
                api_key=s.openai_api_key, base_url=s.openai_base_url, http_client=http,
            )
        return self._client

    async def align_across_groups(
        self,
        group_ids: list[str],
        similarity_threshold: float = 0.85,
        max_candidates: int = 50,
    ) -> list[dict[str, Any]]:
        """Find and propose entity alignments across different group_ids.

        Uses embedding cosine similarity (cross-language capable) with LLM
        verification.  Falls back to character-level Jaccard when embeddings
        are unavailable.

        Returns a list of proposed merges with source/target info and confidence.
        """
        from graphiti_core.nodes import EntityNode

        all_nodes: dict[str, list[EntityNode]] = {}
        for gid in group_ids:
            try:
                nodes = await EntityNode.get_by_group_ids(
                    self.graphiti.driver, [gid], limit=max_candidates
                )
                all_nodes[gid] = nodes
            except Exception:
                all_nodes[gid] = []

        proposals: list[dict[str, Any]] = []
        groups = list(all_nodes.keys())

        for i, g1 in enumerate(groups):
            for g2 in groups[i + 1:]:
                for n1 in all_nodes[g1]:
                    for n2 in all_nodes[g2]:
                        if n1.uuid == n2.uuid:
                            continue
                        sim = self._entity_similarity(n1, n2)
                        if sim >= similarity_threshold:
                            proposals.append({
                                "source_uuid": n1.uuid,
                                "source_name": n1.name,
                                "source_group": g1,
                                "target_uuid": n2.uuid,
                                "target_name": n2.name,
                                "target_group": g2,
                                "confidence": sim,
                                "reason": f"Similarity: {sim:.2f}",
                            })

        if proposals:
            proposals = await self._llm_verify_alignments(proposals)

        return proposals


    async def apply_alignment_proposals(
        self,
        proposals: list[dict[str, Any]],
        *,
        min_confidence: float = 0.90,
        require_llm_verified: bool = True,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Safely write back high-confidence alignment proposals.

        Instead of destructive merges, this method writes :SAME_AS_CANDIDATE links
        so proposals can be audited and reviewed later.
        """
        filtered: list[dict[str, Any]] = []
        for p in proposals:
            conf = float(p.get("confidence", 0.0) or 0.0)
            if conf < min_confidence:
                continue
            if require_llm_verified and not p.get("llm_verified", False):
                continue
            if not p.get("source_uuid") or not p.get("target_uuid"):
                continue
            filtered.append(p)

        if dry_run:
            return {
                "selected": len(filtered),
                "written": 0,
                "dry_run": True,
            }

        written = 0
        for p in filtered:
            try:
                await self.graphiti.driver.execute_query(
                    """
                    MATCH (a:Entity {uuid: $source_uuid}), (b:Entity {uuid: $target_uuid})
                    MERGE (a)-[r:SAME_AS_CANDIDATE]->(b)
                    ON CREATE SET r.uuid = randomUUID(),
                                  r.confidence = $confidence,
                                  r.reason = $reason,
                                  r.llm_verified = $llm_verified,
                                  r.created_at = datetime()
                    ON MATCH SET  r.confidence = $confidence,
                                  r.reason = $reason,
                                  r.llm_verified = $llm_verified,
                                  r.updated_at = datetime()
                    """,
                    source_uuid=p.get("source_uuid"),
                    target_uuid=p.get("target_uuid"),
                    confidence=float(p.get("confidence", 0.0) or 0.0),
                    reason=p.get("reason", ""),
                    llm_verified=bool(p.get("llm_verified", False)),
                )
                written += 1
            except Exception as e:
                logger.warning("Failed to write alignment proposal: %s", e)

        return {
            "selected": len(filtered),
            "written": written,
            "dry_run": False,
        }
    async def _llm_verify_alignments(
        self, proposals: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Use LLM to verify proposed entity alignments."""
        client = await self._get_client()

        batch_desc = "\n".join(
            f"  [{i}] \"{p['source_name']}\" (group={p['source_group']}) "
            f"↔ \"{p['target_name']}\" (group={p['target_group']})"
            for i, p in enumerate(proposals[:20])
        )

        resp = await client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You verify whether entity pairs refer to the same real-world entity. "
                        "Entities may be written in different languages or scripts "
                        "(e.g., '北京' and 'Beijing', '爱因斯坦' and 'Albert Einstein'). "
                        "Return JSON: {\"results\": [{\"index\": 0, \"same_entity\": true/false, "
                        "\"confidence\": 0.0-1.0, \"reason\": \"...\"}]}"
                    ),
                },
                {"role": "user", "content": f"Verify these entity pairs:\n{batch_desc}"},
            ],
            temperature=0.0,
            max_tokens=1500,
            response_format={"type": "json_object"},
        )

        raw = resp.choices[0].message.content or "{}"
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return proposals

        verified = []
        for res in data.get("results", []):
            idx = res.get("index", -1)
            if 0 <= idx < len(proposals) and res.get("same_entity", False):
                p = proposals[idx].copy()
                p["confidence"] = res.get("confidence", p["confidence"])
                p["reason"] = res.get("reason", p["reason"])
                p["llm_verified"] = True
                verified.append(p)

        return verified

    @staticmethod
    def _embedding_similarity(a, b) -> float:
        """Cosine similarity between two EntityNodes using their name_embedding."""
        vec_a = getattr(a, "name_embedding", None)
        vec_b = getattr(b, "name_embedding", None)
        if vec_a is None or vec_b is None:
            return 0.0
        arr_a = np.asarray(vec_a, dtype=np.float64)
        arr_b = np.asarray(vec_b, dtype=np.float64)
        norm_a = np.linalg.norm(arr_a)
        norm_b = np.linalg.norm(arr_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(arr_a, arr_b) / (norm_a * norm_b))

    @staticmethod
    def _name_similarity(a: str, b: str) -> float:
        """Character-level Jaccard similarity (fallback when embeddings are unavailable)."""
        a_lower = re.sub(r"\s+", "", a.lower())
        b_lower = re.sub(r"\s+", "", b.lower())
        if not a_lower or not b_lower:
            return 0.0
        if a_lower == b_lower:
            return 1.0
        a_set = set(a_lower)
        b_set = set(b_lower)
        intersection = a_set & b_set
        union = a_set | b_set
        return len(intersection) / len(union) if union else 0.0

    @classmethod
    def _entity_similarity(cls, a, b) -> float:
        """Best-effort similarity: prefer embedding cosine, fall back to name Jaccard."""
        embed_sim = cls._embedding_similarity(a, b)
        if embed_sim > 0:
            return embed_sim
        return cls._name_similarity(a.name, b.name)
