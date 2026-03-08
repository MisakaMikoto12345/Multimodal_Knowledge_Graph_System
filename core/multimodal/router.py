"""MediaRouter dispatches files to the correct handler based on extension."""

from __future__ import annotations

import logging
from pathlib import Path

from .base import MediaHandler, ProcessedContent

logger = logging.getLogger(__name__)


class MediaRouter:
    """Registry + dispatcher — register handlers, then call ``process``."""

    def __init__(self) -> None:
        self._handlers: dict[str, MediaHandler] = {}

    def register(self, handler: MediaHandler) -> None:
        for ext in handler.supported_extensions():
            self._handlers[ext] = handler
            logger.debug("Registered handler %s for %s", type(handler).__name__, ext)

    async def process(self, file_path: str, **kwargs) -> list[ProcessedContent]:
        ext = Path(file_path).suffix.lower()
        handler = self._handlers.get(ext)
        if handler is None:
            raise ValueError(f"Unsupported file type: {ext}")
        logger.info("Routing %s to %s", file_path, type(handler).__name__)
        return await handler.process(file_path, **kwargs)

    @property
    def supported_extensions(self) -> list[str]:
        return list(self._handlers.keys())
