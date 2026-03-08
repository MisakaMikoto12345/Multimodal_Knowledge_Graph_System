"""Handler for plain text, Markdown, PDF, and DOCX files."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from .base import MediaHandler, ProcessedContent
from .chunker import chunk_text

logger = logging.getLogger(__name__)


class TextHandler(MediaHandler):
    """Handles .txt and .md files."""

    async def process(self, file_path: str, **kwargs) -> list[ProcessedContent]:
        path = Path(file_path)
        raw = path.read_text(encoding="utf-8", errors="replace")
        chunks = chunk_text(raw)
        return [
            ProcessedContent(
                text=raw,
                source_type="text",
                source_name=path.name,
                chunks=chunks,
            )
        ]

    def supported_extensions(self) -> list[str]:
        return [".txt", ".md"]


class PDFHandler(MediaHandler):
    """Handles .pdf files via PyMuPDF (fitz)."""

    async def process(self, file_path: str, **kwargs) -> list[ProcessedContent]:
        import fitz  # PyMuPDF

        path = Path(file_path)
        doc = fitz.open(str(path))
        pages: list[str] = []
        for page in doc:
            text = page.get_text()
            if text.strip():
                pages.append(text.strip())
        doc.close()

        full_text = "\n\n".join(pages)
        if not full_text.strip():
            logger.warning("PDF %s appears to be a scanned document, text extraction empty", path.name)
            return [
                ProcessedContent(
                    text="[Scanned PDF — OCR required]",
                    source_type="pdf",
                    source_name=path.name,
                    metadata={"needs_ocr": True},
                )
            ]

        chunks = chunk_text(full_text)
        return [
            ProcessedContent(
                text=full_text,
                source_type="pdf",
                source_name=path.name,
                metadata={"page_count": len(pages)},
                chunks=chunks,
            )
        ]

    def supported_extensions(self) -> list[str]:
        return [".pdf"]


class DocxHandler(MediaHandler):
    """Handles .docx files via python-docx."""

    async def process(self, file_path: str, **kwargs) -> list[ProcessedContent]:
        from docx import Document

        path = Path(file_path)
        doc = Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        full_text = "\n\n".join(paragraphs)
        chunks = chunk_text(full_text)
        return [
            ProcessedContent(
                text=full_text,
                source_type="text",
                source_name=path.name,
                metadata={"paragraph_count": len(paragraphs)},
                chunks=chunks,
            )
        ]

    def supported_extensions(self) -> list[str]:
        return [".docx"]
