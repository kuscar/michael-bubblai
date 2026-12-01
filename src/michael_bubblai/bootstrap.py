"""Environment diagnostics and uv/Colab bootstrap helpers for ML engines."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel

from michael_bubblai.config import AppSettings, is_colab_environment
from michael_bubblai.media import CommandRunner, run_media_command


class RuntimeStatus(BaseModel):
    """Summary of local or Colab runtime capabilities and cached dependencies."""

    in_colab: bool
    python_version: str
    has_uv: bool
    has_ffmpeg: bool
    has_ffprobe: bool
    gpu_name: str | None
    storage_root: Path
    applio_dir: Path
    applio_ready: bool
    separator_ready: bool


def detect_gpu_name() -> str | None:
    """Return the primary NVIDIA GPU name if `nvidia-smi` succeeds, else None."""
    if shutil.which("nvidia-smi") is None:
        return None
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return lines[0] if lines else None


def check_runtime_status(settings: AppSettings | None = None) -> RuntimeStatus:
    """Inspect environment binaries, GPU availability, storage root, and ML engine readiness."""
    cfg = settings or AppSettings()
    paths = cfg.get_storage_paths()
    applio_dir = paths.cache_root / "applio"

    sep_cli = Path(".venvs/sep/bin/audio-separator")
    sep_importable = False
    if not sep_cli.exists():
        try:
            import audio_separator  # type: ignore[import-not-found]  # noqa: F401

            sep_importable = True
        except ImportError:
            sep_importable = False

    return RuntimeStatus(
        in_colab=is_colab_environment(),
        python_version=sys.version.split()[0],
        has_uv=shutil.which("uv") is not None,
        has_ffmpeg=shutil.which("ffmpeg") is not None,
        has_ffprobe=shutil.which("ffprobe") is not None,
        gpu_name=detect_gpu_name(),
        storage_root=paths.root,
        applio_dir=applio_dir,
        applio_ready=(applio_dir / "core.py").exists(),
        separator_ready=sep_cli.exists() or sep_importable,
    )


def setup_separator_env(
    venv_dir: Path = Path(".venvs/sep"),
    *,
    use_gpu: bool = True,
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> Path:
    """Create an isolated `uv` virtualenv for `audio-separator` (BS-RoFormer + karaoke)."""
    cli_path = venv_dir / "bin" / "audio-separator"
    if cli_path.exists():
        return cli_path

    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    runner(["uv", "venv", "--python", "3.11", str(venv_dir)], log_path=log_path)
    pkg = "audio-separator[gpu]" if use_gpu else "audio-separator[cpu]"
    runner(
        ["uv", "pip", "install", "--python", str(venv_dir / "bin" / "python"), pkg],
        log_path=log_path,
    )
    return cli_path


def setup_applio(
    applio_dir: Path,
    venv_dir: Path = Path(".venvs/rvc"),
    *,
    repo_url: str = "https://github.com/IAHispano/Applio.git",
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> tuple[Path, Path]:
    """Clone Applio into `applio_dir` and provision an isolated `uv` virtualenv for RVC v2."""
    applio_dir.parent.mkdir(parents=True, exist_ok=True)
    if not (applio_dir / "core.py").exists():
        runner(["git", "clone", "--depth", "1", repo_url, str(applio_dir)], log_path=log_path)

    python_path = venv_dir / "bin" / "python"
    if not python_path.exists():
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        runner(["uv", "venv", "--python", "3.11", str(venv_dir)], log_path=log_path)
        req_file = applio_dir / "requirements.txt"
        if req_file.exists():
            runner(
                ["uv", "pip", "install", "--python", str(python_path), "-r", str(req_file)],
                log_path=log_path,
            )

    return applio_dir, python_path
