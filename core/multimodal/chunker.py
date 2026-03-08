"""Smart text chunker that splits long text into manageable segments."""

from __future__ import annotations

import re


def chunk_text(
    text: str,
    max_chars: int = 2000,
    overlap: int = 200,
    separators: list[str] | None = None,
) -> list[str]:
    """Split *text* into chunks of roughly *max_chars*, preferring natural
    boundaries (paragraphs > sentences > words).  Returns at least one chunk.
    """
    if len(text) <= max_chars:
        return [text]

    if separators is None:
        separators = ["\n\n", "\n", "。", ".", "！", "!", "？", "?", "；", ";"]

    chunks: list[str] = []
    remaining = text

    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break

        split_pos = -1
        for sep in separators:
            idx = remaining.rfind(sep, 0, max_chars)
            if idx > max_chars // 4:
                split_pos = idx + len(sep)
                break

        if split_pos <= 0:
            split_pos = max_chars

        chunk = remaining[:split_pos].strip()
        if chunk:
            chunks.append(chunk)

        start_next = max(0, split_pos - overlap)
        remaining = remaining[start_next:]

    return chunks
