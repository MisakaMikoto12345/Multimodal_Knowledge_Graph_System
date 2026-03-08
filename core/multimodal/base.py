"""Abstract base classes and data models for multimodal processing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field


class ProcessedContent(BaseModel):
    """Unified output produced by every media handler."""

    text: str
    source_type: str  # text / image / audio / video / pdf
    source_name: str
    metadata: dict = Field(default_factory=dict)
    reference_time: datetime = Field(default_factory=datetime.now)
    chunks: list[str] | None = None


class MediaHandler(ABC):
    """Base class that every modality-specific handler must implement."""

    @abstractmethod
    async def process(self, file_path: str, **kwargs) -> list[ProcessedContent]:
        ...

    @abstractmethod
    def supported_extensions(self) -> list[str]:
        ...

    def can_handle(self, file_path: str) -> bool:
        ext = Path(file_path).suffix.lower()
        return ext in self.supported_extensions()
