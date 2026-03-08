"""Generate natural-language answers grounded in knowledge graph context."""

from __future__ import annotations

import json
import logging

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

_ANSWER_SYSTEM = """\
You are a knowledge graph QA assistant. Answer the user's question based ONLY
on the provided graph context. Rules:
1. Base your answer strictly on the given facts. If the context is insufficient, say so.
2. Cite specific facts from the context to support your answer.
3. Include temporal information when available (valid_at / invalid_at).
4. Be concise but thorough.
5. At the end, suggest 1-2 follow-up questions the user might want to ask.
6. Respond in the same language as the user's question.
"""


async def generate_answer(
    client: AsyncOpenAI,
    question: str,
    context: str,
    model: str = "gpt-4.1-mini",
) -> dict:
    """Generate an answer using the graph context.

    Returns {"answer": str, "confidence": float, "follow_up_questions": list[str]}.
    """
    if not context.strip():
        return {
            "answer": "I don't have enough information in the knowledge graph to answer this question.",
            "confidence": 0.0,
            "follow_up_questions": [],
        }

    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _ANSWER_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"## Knowledge Graph Context\n{context}\n\n"
                    f"## Question\n{question}\n\n"
                    "Respond with JSON: "
                    '{"answer": "...", "confidence": 0.0-1.0, "follow_up_questions": ["..."]}'
                ),
            },
        ],
        temperature=0.1,
        max_tokens=1500,
        response_format={"type": "json_object"},
    )

    raw = resp.choices[0].message.content or "{}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"answer": raw, "confidence": 0.5, "follow_up_questions": []}

    return {
        "answer": data.get("answer", raw),
        "confidence": float(data.get("confidence", 0.5)),
        "follow_up_questions": data.get("follow_up_questions", []),
    }
