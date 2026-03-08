"""Query rewriting and intent detection for the QA pipeline."""

from __future__ import annotations

import json
import logging
from enum import Enum

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


class QueryIntent(str, Enum):
    FACT = "fact"
    EXPLORE = "explore"
    REASONING = "reasoning"
    TEMPORAL = "temporal"
    SUMMARY = "summary"


_REWRITE_SYSTEM = """\
You are a query analysis assistant for a knowledge graph QA system.
Given a user question (and optional conversation history), output JSON:
{
  "intent": "fact" | "explore" | "reasoning" | "temporal" | "summary",
  "rewritten_query": "improved query for graph search",
  "keywords": ["key", "search", "terms"]
}

Intent definitions:
- fact: direct factual question ("Who is X?", "What is Y?")
- explore: open-ended exploration of an entity ("Tell me about X")
- reasoning: relationship or inference question ("How are X and Y related?")
- temporal: time-specific question ("What happened in 2020?")
- summary: high-level overview ("Overview of X domain")

If conversation history is provided, incorporate context into the rewritten query.
"""


async def rewrite_query(
    client: AsyncOpenAI,
    question: str,
    conversation_history: list[dict] | None = None,
    model: str = "gpt-4.1-mini",
) -> tuple[QueryIntent, str, list[str]]:
    """Analyse intent and rewrite query for optimal graph search.

    Returns (intent, rewritten_query, keywords).
    """
    messages: list[dict] = [{"role": "system", "content": _REWRITE_SYSTEM}]

    user_content = f"Question: {question}"
    if conversation_history:
        history_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}"
            for m in conversation_history[-6:]
        )
        user_content = f"Conversation history:\n{history_text}\n\nNew question: {question}"

    messages.append({"role": "user", "content": user_content})

    resp = await client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore[arg-type]
        temperature=0.0,
        max_tokens=300,
        response_format={"type": "json_object"},
    )

    raw = resp.choices[0].message.content or "{}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return QueryIntent.FACT, question, question.split()

    intent_str = data.get("intent", "fact")
    try:
        intent = QueryIntent(intent_str)
    except ValueError:
        intent = QueryIntent.FACT

    rewritten = data.get("rewritten_query", question)
    keywords = data.get("keywords", [])

    logger.info("Intent=%s, rewritten=%r", intent, rewritten)
    return intent, rewritten, keywords
