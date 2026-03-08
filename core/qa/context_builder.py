"""Assembles graph search results into a coherent context for the LLM."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def build_context(
    edges: list = None,
    nodes: list = None,
    communities: list = None,
    max_context_chars: int = 6000,
) -> str:
    """Format search results into a context string for the answer generator."""
    parts: list[str] = []
    char_count = 0

    if edges:
        parts.append("## Relevant Facts (Edges)")
        for e in edges:
            fact = getattr(e, "fact", str(e))
            valid_at = getattr(e, "valid_at", None)
            invalid_at = getattr(e, "invalid_at", None)

            line = f"- {fact}"
            if valid_at:
                line += f" (valid from: {valid_at})"
            if invalid_at:
                line += f" (invalid after: {invalid_at})"

            if char_count + len(line) > max_context_chars:
                break
            parts.append(line)
            char_count += len(line)

    if nodes:
        parts.append("\n## Relevant Entities (Nodes)")
        for n in nodes:
            name = getattr(n, "name", "")
            summary = getattr(n, "summary", "")
            line = f"- **{name}**: {summary[:200]}"
            if char_count + len(line) > max_context_chars:
                break
            parts.append(line)
            char_count += len(line)

    if communities:
        parts.append("\n## Community Summaries")
        for c in communities:
            summary = getattr(c, "summary", str(c))
            line = f"- {summary[:300]}"
            if char_count + len(line) > max_context_chars:
                break
            parts.append(line)
            char_count += len(line)

    context = "\n".join(parts)
    logger.debug("Built context: %d chars from %d edges, %d nodes",
                 len(context), len(edges or []), len(nodes or []))
    return context
