"""Tests for YouTube URL validation and mocked yt-dlp downloads."""

from pathlib import Path
from typing import Any

import pytest

from michael_bubblai.youtube import (
    YouTubeDownloadError,
    download_youtube_video,
    validate_youtube_url,
)


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ?t=42",
        "https://m.youtube.com/watch?v=abc123&list=PL123",
        "https://www.youtube.com/shorts/xyz789",
    ],
)
def test_validate_youtube_url_accepts_valid_urls(url: str) -> None:
    assert validate_youtube_url(url) == url


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "https://www.youtube.com/watch?v=abc rm -rf /",
        "file:///etc/passwd",
        "https://evil.example.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch",
        "https://youtu.be/",
        "https://www.youtube.com/playlist?list=PL123",
    ],
)
def test_validate_youtube_url_rejects_unsafe_or_invalid_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_youtube_url(bad_url)


def test_download_youtube_video_with_mock_ydl(tmp_path: Path) -> None:
    out_dir = tmp_path / "source"
    log_path = tmp_path / "job.log"

    class FakeYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> "FakeYDL":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            assert download is True
            self.opts["logger"].info(f"Downloading {url}")
            (out_dir / "source.mp4").write_bytes(b"fake-mp4")
            return {"id": "buble123", "title": "Cozy Fireplace Mix", "duration": 3600}

        def prepare_filename(self, info: dict[str, Any]) -> str:
            return str(out_dir / "source.mp4")

    result = download_youtube_video(
        "https://www.youtube.com/watch?v=buble123",
        out_dir,
        log_path=log_path,
        ydl_factory=FakeYDL,
    )

    assert result.video_id == "buble123"
    assert result.title == "Cozy Fireplace Mix"
    assert result.duration_seconds == 3600.0
    assert result.media_path == out_dir / "source.mp4"
    assert "Downloading" in log_path.read_text(encoding="utf-8")


def test_download_youtube_video_caps_resolution_at_1080p_h264(tmp_path: Path) -> None:
    captured_opts: dict[str, Any] = {}
    out_dir = tmp_path / "source"

    class CapturingYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            captured_opts.update(opts)

        def __enter__(self) -> "CapturingYDL":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            (out_dir / "source.mp4").write_bytes(b"mp4")
            return {"id": "abc", "title": "Song", "duration": 120}

        def prepare_filename(self, info: dict[str, Any]) -> str:
            return str(out_dir / "source.mp4")

    download_youtube_video(
        "https://www.youtube.com/watch?v=abc",
        out_dir,
        max_height=1080,
        ydl_factory=CapturingYDL,
    )
    fmt = captured_opts["format"]
    assert "height<=1080" in fmt
    assert "vcodec^=avc1" in fmt


def test_download_youtube_video_raises_when_missing_output(tmp_path: Path) -> None:
    class EmptyYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            pass

        def __enter__(self) -> "EmptyYDL":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            return {"id": "x", "title": "Missing", "duration": 10}

        def prepare_filename(self, info: dict[str, Any]) -> str:
            return str(tmp_path / "missing.mp4")

    with pytest.raises(YouTubeDownloadError):
        download_youtube_video(
            "https://youtu.be/buble123",
            tmp_path / "source",
            ydl_factory=EmptyYDL,
        )
