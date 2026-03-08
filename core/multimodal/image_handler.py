"""Handler for image files — sends to GPT-4o vision for description."""

from __future__ import annotations

import base64
import logging
from pathlib import Path

from .base import MediaHandler, ProcessedContent

logger = logging.getLogger(__name__)

_VISION_SYSTEM = (
    "You are an expert image analyst. Describe the contents of the image in detail, "
    "including any text, diagrams, charts, people, objects, and relationships visible. "
    "Output structured, factual text suitable for knowledge graph extraction."
)


class ImageHandler(MediaHandler):
    """Sends images to a vision-capable LLM and returns the description."""

    def __init__(self, openai_client=None):
        self._client = openai_client

    async def _get_client(self):
        if self._client is None:
            import httpx
            from openai import AsyncOpenAI
            from core.config import get_settings

            s = get_settings()
            http = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(120.0))
            self._client = AsyncOpenAI(
                api_key=s.openai_api_key,
                base_url=s.openai_base_url,
                http_client=http,
            )
        return self._client

    async def process(self, file_path: str, **kwargs) -> list[ProcessedContent]:
        path = Path(file_path)
        context_text = kwargs.get("context_text") or ""
        img_bytes = path.read_bytes()
        b64 = base64.b64encode(img_bytes).decode()
        suffix = path.suffix.lower().lstrip(".")
        mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "gif": "gif", "webp": "webp"}.get(
            suffix, "jpeg"
        )
        data_url = f"data:image/{mime};base64,{b64}"

        user_prompt = "Please describe this image in detail."
        if context_text:
            user_prompt = (
                f"The user provided the following context about this image:\n"
                f"---\n{context_text}\n---\n\n"
                f"Please describe this image in detail, taking the above context into account."
            )

        client = await self._get_client()
        resp = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": _VISION_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            max_tokens=1500,
        )

        description = resp.choices[0].message.content or "[No description generated]"
        logger.info("Image %s described: %d chars", path.name, len(description))

        return [
            ProcessedContent(
                text=description,
                source_type="image",
                source_name=path.name,
                metadata={"original_format": suffix, "size_bytes": len(img_bytes)},
            )
        ]

    def supported_extensions(self) -> list[str]:
        return [".jpg", ".jpeg", ".png", ".gif", ".webp"]
