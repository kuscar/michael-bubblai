"""Safe YouTube URL validation and yt-dlp download wrapper."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel

_ALLOWED_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}


class YouTubeDownloadError(RuntimeError):
    """Raised when a YouTube URL is invalid or yt-dlp fails."""


class YouTubeDownloadResult(BaseModel):
    """Metadata and local file path for a downloaded YouTube video."""

    url: str
    video_id: str
    title: str
    duration_seconds: float
    media_path: Path


def validate_youtube_url(url: str) -> str:
    """Validate that `url` is a clean http(s) YouTube video URL and return it normalized."""
    stripped = url.strip()
    if not stripped or any(ch.isspace() for ch in stripped):
        raise ValueError("YouTube URL must not be empty or contain whitespace.")

    parsed = urlparse(stripped)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme {parsed.scheme!r}; expected http or https.")

    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_HOSTS:
        raise ValueError(f"Unsupported host {host!r}; expected a youtube.com or youtu.be URL.")

    if host in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/")[0]
        if not video_id:
            raise ValueError("Short youtu.be URL is missing a video ID.")
        return stripped

    if parsed.path == "/watch":
        video_ids = parse_qs(parsed.query).get("v", [])
        if not video_ids or not video_ids[0].strip():
            raise ValueError("YouTube /watch URL is missing the 'v' video ID parameter.")
        return stripped

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) >= 2 and parts[0] in {"shorts", "live", "embed"} and parts[1]:
        return stripped

    raise ValueError(f"URL path {parsed.path!r} does not point to a supported YouTube video.")


class _FileLogger:
    """Minimal yt-dlp compatible logger writing to an optional job log file."""

    def __init__(self, log_path: Path | None) -> None:
        self._log_path = log_path
        self._py_logger = logging.getLogger("michael_bubblai.yt_dlp")

    def _write(self, level: str, msg: str) -> None:
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[yt-dlp:{level}] {msg}\n")

    def debug(self, msg: str) -> None:
        self._write("DEBUG", msg)

    def info(self, msg: str) -> None:
        self._write("INFO", msg)

    def warning(self, msg: str) -> None:
        self._write("WARNING", msg)

    def error(self, msg: str) -> None:
        self._py_logger.error("%s", msg)
        self._write("ERROR", msg)


def build_video_format_selector(max_height: int = 1080) -> str:
    """Build a yt-dlp format selector capped at `max_height`, preferring H.264 MP4 over AV1."""
    if max_height <= 0:
        raise ValueError("max_height must be positive.")
    return (
        f"bv*[height<={max_height}][vcodec^=avc1][ext=mp4]+ba[ext=m4a]/"
        f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/"
        f"bv*[height<={max_height}]+ba/"
        f"b[height<={max_height}]/b"
    )


def download_youtube_video(
    url: str,
    output_dir: Path,
    *,
    max_height: int = 1080,
    log_path: Path | None = None,
    ydl_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> YouTubeDownloadResult:
    """Download best video+audio (capped at `max_height`, H.264 MP4 preferred) using yt-dlp."""
    validated_url = validate_youtube_url(url)
    output_dir.mkdir(parents=True, exist_ok=True)

    if ydl_factory is None:
        import yt_dlp  # type: ignore[import-untyped]

        ydl_factory = yt_dlp.YoutubeDL

    ydl_opts: dict[str, Any] = {
        "outtmpl": str(output_dir / "source.%(ext)s"),
        "format": build_video_format_selector(max_height),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": False,
        "logger": _FileLogger(log_path),
    }

    try:
        with ydl_factory(ydl_opts) as ydl:
            info = ydl.extract_info(validated_url, download=True)
            if not info:
                raise YouTubeDownloadError("yt-dlp returned empty metadata.")
            expected_path = Path(ydl.prepare_filename(info))
    except Exception as exc:
        if isinstance(exc, YouTubeDownloadError):
            raise
        raise YouTubeDownloadError(f"Failed to download {validated_url}: {exc}") from exc

    candidates = [
        output_dir / "source.mp4",
        expected_path.with_suffix(".mp4"),
        expected_path,
    ]
    media_path = next((p for p in candidates if p.exists()), None)
    if media_path is None:
        matches = sorted(output_dir.glob("source.*"))
        media_path = matches[0] if matches else None

    if media_path is None or not media_path.exists():
        raise YouTubeDownloadError(f"Downloaded media file was not found in {output_dir}.")

    return YouTubeDownloadResult(
        url=validated_url,
        video_id=str(info.get("id") or "unknown"),
        title=str(info.get("title") or "Untitled"),
        duration_seconds=float(info.get("duration") or 0.0),
        media_path=media_path,
    )
