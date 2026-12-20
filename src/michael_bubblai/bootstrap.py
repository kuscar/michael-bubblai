"""Environment diagnostics and uv/Colab bootstrap helpers for ML engines."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel

from michael_bubblai.config import AppSettings, is_colab_environment
from michael_bubblai.media import CommandRunner, run_media_command


def _build_pip_env() -> dict[str, str] | None:
    """Populate `SDKROOT` on macOS so source wheels (e.g. diffq, webrtcvad) compile cleanly."""
    if sys.platform != "darwin" or os.environ.get("SDKROOT"):
        return None
    if shutil.which("xcrun") is None:
        return None
    proc = subprocess.run(
        ["xcrun", "--show-sdk-path"],
        capture_output=True,
        text=True,
        check=False,
    )
    sdk_path = (proc.stdout or "").strip()
    if proc.returncode != 0 or not sdk_path:
        return None
    env = os.environ.copy()
    env["SDKROOT"] = sdk_path
    return env


class RuntimeStatus(BaseModel):
    """Summary of local or Colab runtime capabilities and cached dependencies."""

    in_colab: bool
    python_version: str
    has_uv: bool
    has_ffmpeg: bool
    has_ffprobe: bool
    gpu_name: str | None
    accelerator: str
    storage_root: Path
    applio_dir: Path
    applio_ready: bool
    separator_ready: bool


def detect_gpu_name() -> str | None:
    """Return the primary (highest-VRAM) NVIDIA GPU name if `nvidia-smi` succeeds, else None."""
    if shutil.which("nvidia-smi") is None:
        return None
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.total,name", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    best_mem = -1
    best_name: str | None = None
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",", maxsplit=2)]
        if len(parts) != 3:
            continue
        try:
            mem_mib = int(float(parts[1]))
        except ValueError:
            mem_mib = 0
        if mem_mib > best_mem:
            best_mem = mem_mib
            best_name = parts[2]
    return best_name


def detect_best_gpu_index() -> str:
    """Return the CUDA index (as a string) of the highest-VRAM NVIDIA GPU, defaulting to `'0'`."""
    if shutil.which("nvidia-smi") is None:
        return "0"
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return "0"
    best_idx = "0"
    best_mem = -1
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",", maxsplit=1)]
        if len(parts) != 2:
            continue
        try:
            mem_mib = int(float(parts[1]))
        except ValueError:
            continue
        if mem_mib > best_mem:
            best_mem = mem_mib
            best_idx = parts[0]
    return best_idx


def detect_accelerator(gpu_name: str | None = None) -> str:
    """Return a concise accelerator identifier: `cuda:<gpu>`, `mps`, or `cpu`."""
    resolved_gpu = detect_gpu_name() if gpu_name is None else gpu_name
    if resolved_gpu:
        return f"cuda:{resolved_gpu}"
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mps"
    return "cpu"


def check_runtime_status(settings: AppSettings | None = None) -> RuntimeStatus:
    """Inspect environment binaries, GPU/MPS availability, storage root, and ML readiness."""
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

    gpu_name = detect_gpu_name()
    return RuntimeStatus(
        in_colab=is_colab_environment(),
        python_version=sys.version.split()[0],
        has_uv=shutil.which("uv") is not None,
        has_ffmpeg=shutil.which("ffmpeg") is not None,
        has_ffprobe=shutil.which("ffprobe") is not None,
        gpu_name=gpu_name,
        accelerator=detect_accelerator(gpu_name),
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
    runner(["uv", "venv", "--allow-existing", "--python", "3.11", str(venv_dir)], log_path=log_path)
    pkg = "audio-separator[gpu]" if use_gpu else "audio-separator[cpu]"
    pip_env = _build_pip_env()
    pip_kwargs: dict[str, object] = {"log_path": log_path}
    if pip_env is not None:
        pip_kwargs["env"] = pip_env
    runner(
        ["uv", "pip", "install", "--python", str(venv_dir / "bin" / "python"), pkg],
        **pip_kwargs,
    )
    return cli_path


def setup_applio(
    applio_dir: Path,
    venv_dir: Path = Path(".venvs/rvc"),
    *,
    repo_url: str = "https://github.com/IAHispano/Applio.git",
    download_prerequisites: bool = False,
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> tuple[Path, Path]:
    """Clone Applio into `applio_dir` and provision an isolated `uv` virtualenv for RVC v2."""
    applio_dir.parent.mkdir(parents=True, exist_ok=True)
    if not (applio_dir / "core.py").exists():
        runner(["git", "clone", "--depth", "1", repo_url, str(applio_dir)], log_path=log_path)

    python_path = venv_dir / "bin" / "python"
    installed_marker = venv_dir / ".applio-deps-installed"
    if not installed_marker.exists():
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        runner(
            ["uv", "venv", "--allow-existing", "--python", "3.11", str(venv_dir)],
            log_path=log_path,
        )
        req_engine = applio_dir / "requirements-engine.txt"
        req_file = req_engine if req_engine.exists() else (applio_dir / "requirements.txt")
        if req_file.exists():
            pip_env = _build_pip_env()
            pip_kwargs: dict[str, object] = {"log_path": log_path}
            if pip_env is not None:
                pip_kwargs["env"] = pip_env
            runner(
                ["uv", "pip", "install", "--python", str(python_path), "-r", str(req_file)],
                **pip_kwargs,
            )
        if venv_dir.exists():
            installed_marker.write_text("ok\n", encoding="utf-8")

    if download_prerequisites:
        rmvpe_path = applio_dir / "rvc" / "models" / "predictors" / "rmvpe.pt"
        if not rmvpe_path.exists():
            runner(
                [
                    os.path.abspath(python_path),
                    os.path.abspath(applio_dir / "core.py"),
                    "prerequisites",
                    "--no-exe",
                ],
                log_path=log_path,
                cwd=applio_dir,
            )

    return applio_dir, python_path
