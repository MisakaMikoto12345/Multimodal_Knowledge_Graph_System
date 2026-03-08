"""QA Pipeline — the main entry point for knowledge-graph question answering.

Flow:
  1. Query rewriting & intent detection
  2. Hybrid search via Graphiti
  3. Context assembly
  4. LLM answer generation with source citation
"""

from __future__ import annotations

import logging
from datetime import datetime

from pydantic import BaseModel, Field

from graphiti_core import Graphiti
from graphiti_core.search.search_config_recipes import (
    EDGE_HYBRID_SEARCH_RRF,
    NODE_HYBRID_SEARCH_RRF,
    COMBINED_HYBRID_SEARCH_CROSS_ENCODER,
)

from .query_rewriter import QueryIntent, rewrite_query
from .context_builder import build_context
from .answer_generator import generate_answer

logger = logging.getLogger(__name__)


class SourceReference(BaseModel):
    type: str  # edge / node / episode
    uuid: str
    content: str
    valid_at: datetime | None = None
    invalid_at: datetime | None = None


class QARequest(BaseModel):
    question: str
    group_ids: list[str] | None = None
    conversation_history: list[dict] | None = None
    mode: str = "auto"  # auto / fact / explore / reasoning / temporal / summary


class QAResponse(BaseModel):
    answer: str
    confidence: float
    sources: list[SourceReference] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    intent: str = ""
    rewritten_query: str = ""


_INTENT_TO_CONFIG = {
    QueryIntent.FACT: EDGE_HYBRID_SEARCH_RRF,
    QueryIntent.EXPLORE: NODE_HYBRID_SEARCH_RRF,
    QueryIntent.REASONING: COMBINED_HYBRID_SEARCH_CROSS_ENCODER,
    QueryIntent.TEMPORAL: EDGE_HYBRID_SEARCH_RRF,
    QueryIntent.SUMMARY: NODE_HYBRID_SEARCH_RRF,
}


class QAPipeline:
    """End-to-end QA over a Graphiti knowledge graph."""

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

    async def answer(self, request: QARequest) -> QAResponse:
        client = await self._get_client()

        # Step 1: intent detection & query rewriting
        if request.mode == "auto":
            intent, rewritten, keywords = await rewrite_query(
                client, request.question, request.conversation_history
            )
        else:
            try:
                intent = QueryIntent(request.mode)
            except ValueError:
                intent = QueryIntent.FACT
            rewritten = request.question
            keywords = []

        # Step 2: hybrid search
        search_config = _INTENT_TO_CONFIG.get(intent, EDGE_HYBRID_SEARCH_RRF)
        search_config = search_config.model_copy(deep=True)
        search_config.limit = 10

        search_results = await self.graphiti._search(
            query=rewritten,
            config=search_config,
            group_ids=request.group_ids,
        )

        edges = search_results.edges if hasattr(search_results, "edges") else []
        nodes = search_results.nodes if hasattr(search_results, "nodes") else []
        communities = search_results.communities if hasattr(search_results, "communities") else []

        # Step 3: build context
        context = build_context(edges=edges, nodes=nodes, communities=communities)

        # Step 4: generate answer
        result = await generate_answer(client, request.question, context)

        # Build source references
        sources: list[SourceReference] = []
        for e in edges:
            sources.append(SourceReference(
                type="edge",
                uuid=getattr(e, "uuid", ""),
                content=getattr(e, "fact", str(e)),
                valid_at=getattr(e, "valid_at", None),
                invalid_at=getattr(e, "invalid_at", None),
            ))
        for n in nodes:
            sources.append(SourceReference(
                type="node",
                uuid=getattr(n, "uuid", ""),
                content=f"{getattr(n, 'name', '')}: {getattr(n, 'summary', '')}",
            ))

        return QAResponse(
            answer=result["answer"],
            confidence=result["confidence"],
            sources=sources,
            follow_up_questions=result.get("follow_up_questions", []),
            intent=intent.value,
            rewritten_query=rewritten,
        )
