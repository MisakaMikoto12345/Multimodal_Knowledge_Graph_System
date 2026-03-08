"""Handler for video files — keyframe extraction + audio transcription."""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

from .base import MediaHandler, ProcessedContent
from .audio_handler import AudioHandler
from .image_handler import ImageHandler
from .chunker import chunk_text

logger = logging.getLogger(__name__)


class VideoHandler(MediaHandler):
    """Extracts keyframes + audio track, then combines descriptions."""

    def __init__(self, openai_client=None, frame_interval: int = 30):
        """
        Args:
            frame_interval: extract one frame every N seconds.
        """
        self._client = openai_client
        self._frame_interval = frame_interval
        self._audio_handler = AudioHandler(openai_client)
        self._image_handler = ImageHandler(openai_client)

    async def process(self, file_path: str, **kwargs) -> list[ProcessedContent]:
        path = Path(file_path)
        context_text = kwargs.get("context_text") or ""

        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = Path(tmpdir) / "audio.mp3"
            frames_dir = Path(tmpdir) / "frames"
            frames_dir.mkdir()

            self._extract_audio(path, audio_path)
            frame_paths = self._extract_frames(path, frames_dir)

            transcript = ""
            if audio_path.exists() and audio_path.stat().st_size > 0:
                audio_results = await self._audio_handler.process(str(audio_path))
                transcript = audio_results[0].text if audio_results else ""

            frame_descriptions: list[str] = []
            for fp in frame_paths[:10]:
                try:
                    img_results = await self._image_handler.process(
                        str(fp), context_text=context_text,
                    )
                    if img_results:
                        ts = fp.stem.replace("frame_", "").replace("s", "")
                        frame_descriptions.append(f"[{ts}s] {img_results[0].text}")
                except Exception as e:
                    logger.warning("Failed to describe frame %s: %s", fp.name, e)

            parts = []
            if transcript:
                parts.append(f"## Audio Transcript\n{transcript}")
            if frame_descriptions:
                parts.append("## Keyframe Descriptions\n" + "\n\n".join(frame_descriptions))

            combined = "\n\n".join(parts) if parts else "[Video processing failed]"
            chunks = chunk_text(combined)

            return [
                ProcessedContent(
                    text=combined,
                    source_type="video",
                    source_name=path.name,
                    metadata={
                        "frame_count": len(frame_paths),
                        "has_transcript": bool(transcript),
                    },
                    chunks=chunks,
                )
            ]

    def _extract_audio(self, video_path: Path, output_path: Path) -> None:
        try:
            subprocess.run(
                ["ffmpeg", "-i", str(video_path), "-vn", "-acodec", "libmp3lame",
                 "-q:a", "4", str(output_path), "-y"],
                capture_output=True, check=True, timeout=300,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.warning("Audio extraction failed: %s", e)

    def _extract_frames(self, video_path: Path, output_dir: Path) -> list[Path]:
        try:
            subprocess.run(
                ["ffmpeg", "-i", str(video_path),
                 "-vf", f"fps=1/{self._frame_interval}",
                 str(output_dir / "frame_%04ds.jpg"), "-y"],
                capture_output=True, check=True, timeout=300,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.warning("Frame extraction failed: %s", e)
            return []

        return sorted(output_dir.glob("*.jpg"))

    def supported_extensions(self) -> list[str]:
        return [".mp4", ".avi", ".mkv", ".mov", ".webm"]
