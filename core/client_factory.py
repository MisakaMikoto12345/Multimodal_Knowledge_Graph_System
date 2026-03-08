"""Factory for creating Graphiti, LLM, and Embedder instances.

Key: all httpx clients use ``trust_env=False`` so that local system proxies
do not interfere with outgoing API calls.
"""

from __future__ import annotations

import httpx
from openai import AsyncOpenAI

from graphiti_core import Graphiti
from graphiti_core.llm_client import OpenAIClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient

from .config import Settings, get_settings

_HTTP_TIMEOUT = httpx.Timeout(120.0, connect=30.0)


def _make_async_openai(settings: Settings) -> AsyncOpenAI:
    http_client = httpx.AsyncClient(trust_env=False, timeout=_HTTP_TIMEOUT)
    return AsyncOpenAI(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        http_client=http_client,
    )


def create_llm_client(settings: Settings | None = None) -> OpenAIClient:
    s = settings or get_settings()
    config = LLMConfig(
        api_key=s.openai_api_key,
        base_url=s.openai_base_url,
        model=s.llm_model,
        small_model=s.llm_small_model,
    )
    return OpenAIClient(config=config, client=_make_async_openai(s))


def create_embedder(settings: Settings | None = None) -> OpenAIEmbedder:
    s = settings or get_settings()
    config = OpenAIEmbedderConfig(
        api_key=s.openai_api_key,
        base_url=s.openai_base_url,
        embedding_model=s.embedding_model,
    )
    return OpenAIEmbedder(config=config, client=_make_async_openai(s))


def create_cross_encoder(settings: Settings | None = None) -> OpenAIRerankerClient:
    s = settings or get_settings()
    config = LLMConfig(
        api_key=s.openai_api_key,
        base_url=s.openai_base_url,
        model=s.llm_model,
        small_model=s.llm_small_model,
    )
    return OpenAIRerankerClient(config=config)


async def create_graphiti(settings: Settings | None = None) -> Graphiti:
    """Create a fully-configured Graphiti instance and build indices."""
    s = settings or get_settings()
    graphiti = Graphiti(
        s.neo4j_uri,
        s.neo4j_user,
        s.neo4j_password,
        llm_client=create_llm_client(s),
        embedder=create_embedder(s),
        cross_encoder=create_cross_encoder(s),
    )
    await graphiti.build_indices_and_constraints()
    return graphiti
