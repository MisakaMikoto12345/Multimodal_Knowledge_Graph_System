"""Handler for audio files — transcription via OpenAI Whisper API."""

from __future__ import annotations

import logging
from pathlib import Path

from .base import MediaHandler, ProcessedContent
from .chunker import chunk_text

logger = logging.getLogger(__name__)


class AudioHandler(MediaHandler):
    """Transcribes audio using OpenAI Whisper API (or faster-whisper locally)."""

    def __init__(self, openai_client=None, use_local: bool = False):
        self._client = openai_client
        self._use_local = use_local

    async def _get_client(self):
        if self._client is None:
            import httpx
            from openai import AsyncOpenAI
            from core.config import get_settings

            s = get_settings()
            http = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(300.0))
            self._client = AsyncOpenAI(
                api_key=s.openai_api_key,
                base_url=s.openai_base_url,
                http_client=http,
            )
        return self._client

    async def process(self, file_path: str, **kwargs) -> list[ProcessedContent]:
        path = Path(file_path)

        if self._use_local:
            transcript = await self._transcribe_local(path)
        else:
            transcript = await self._transcribe_api(path)

        chunks = chunk_text(transcript)
        return [
            ProcessedContent(
                text=transcript,
                source_type="audio",
                source_name=path.name,
                metadata={"format": path.suffix.lower()},
                chunks=chunks,
            )
        ]

    async def _transcribe_api(self, path: Path) -> str:
        client = await self._get_client()
        with open(path, "rb") as f:
            resp = await client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                response_format="text",
            )
        logger.info("Audio %s transcribed: %d chars", path.name, len(resp))
        return resp

    async def _transcribe_local(self, path: Path) -> str:
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise ImportError("Install faster-whisper: pip install faster-whisper")

        model = WhisperModel("base", compute_type="int8")
        segments, _ = model.transcribe(str(path))
        texts = [seg.text for seg in segments]
        transcript = " ".join(texts)
        logger.info("Audio %s transcribed locally: %d chars", path.name, len(transcript))
        return transcript

    def supported_extensions(self) -> list[str]:
        return [".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm"]
