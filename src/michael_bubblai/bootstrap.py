"""Environment diagnostics and uv/Colab bootstrap helpers for ML engines."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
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
    facefusion_dir: Path | None = None
    facefusion_ready: bool = False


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


def detect_gpu_indices() -> list[str]:
    """Return available NVIDIA GPU indices sorted by VRAM descending (empty if none)."""
    if shutil.which("nvidia-smi") is None:
        return []
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    gpus: list[tuple[int, str]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",", maxsplit=1)]
        if len(parts) != 2:
            continue
        try:
            mem_mib = int(float(parts[1]))
        except ValueError:
            continue
        gpus.append((mem_mib, parts[0]))
    gpus.sort(key=lambda item: item[0], reverse=True)
    return [idx for _, idx in gpus]


def detect_best_gpu_index() -> str:
    """Return the CUDA index (as a string) of the highest-VRAM NVIDIA GPU, defaulting to `'0'`."""
    indices = detect_gpu_indices()
    return indices[0] if indices else "0"


_CUDA_VERSION_RE = re.compile(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)")


def detect_cuda_major_version() -> int | None:
    """Parse the major CUDA version reported by `nvidia-smi`, or None if unavailable."""
    if shutil.which("nvidia-smi") is None:
        return None
    proc = subprocess.run(
        ["nvidia-smi"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    match = _CUDA_VERSION_RE.search(proc.stdout or "")
    return int(match.group(1)) if match else None


_FFMPEG_VERSION_RE = re.compile(r"ffmpeg version\s+(?:n)?(\d+)\.")
_MODERN_FFMPEG_LINUX_URL = (
    "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/"
    "ffmpeg-master-latest-linux64-gpl.tar.xz"
)


def detect_ffmpeg_major_version(ffmpeg_bin: str = "ffmpeg") -> int | None:
    """Return the major FFmpeg version number (e.g. 4, 7, 8), or None if unavailable."""
    exe = shutil.which(ffmpeg_bin)
    if exe is None:
        return None
    proc = subprocess.run([exe, "-version"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    first_line = (proc.stdout or "").splitlines()[:1]
    if not first_line:
        return None
    match = _FFMPEG_VERSION_RE.search(first_line[0])
    return int(match.group(1)) if match else None


def ensure_modern_ffmpeg(bin_dir: Path, *, min_major: int = 6) -> Path | None:
    """Ensure a modern `ffmpeg`/`ffprobe` (>= `min_major`) is available for FaceFusion."""
    venv_ffmpeg = bin_dir / "ffmpeg"
    venv_ffprobe = bin_dir / "ffprobe"
    if venv_ffmpeg.exists() and venv_ffprobe.exists():
        return venv_ffmpeg

    sys_major = detect_ffmpeg_major_version()
    if sys_major is not None and sys_major >= min_major:
        return None

    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        return None

    bin_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive_path = Path(tmp) / "ffmpeg.tar.xz"
        urllib.request.urlretrieve(_MODERN_FFMPEG_LINUX_URL, archive_path)
        with tarfile.open(archive_path, mode="r:xz") as tar:
            for member in tar.getmembers():
                base = Path(member.name).name
                if member.isfile() and base in {"ffmpeg", "ffprobe"}:
                    src = tar.extractfile(member)
                    if src is None:
                        continue
                    dest = bin_dir / base
                    dest.write_bytes(src.read())
                    dest.chmod(0o755)
    return venv_ffmpeg if venv_ffmpeg.exists() else None


def has_nvenc_encoder() -> bool:
    """Return True if local `ffmpeg` exposes the `h264_nvenc` hardware encoder."""
    if shutil.which("ffmpeg") is None or detect_gpu_name() is None:
        return False
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    return "h264_nvenc" in (proc.stdout or "")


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
    facefusion_dir = paths.cache_root / "facefusion"

    sep_cli = Path(".venvs/sep/bin/audio-separator")
    sep_importable = False
    if not sep_cli.exists():
        try:
            import audio_separator  # type: ignore[import-not-found]  # noqa: F401

            sep_importable = True
        except ImportError:
            sep_importable = False

    gpu_name = detect_gpu_name()
    face_venv_marker = Path(".venvs/face/.facefusion-deps-installed")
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
        facefusion_dir=facefusion_dir,
        facefusion_ready=(facefusion_dir / "facefusion.py").exists() and face_venv_marker.exists(),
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


def _parse_facefusion_requirements(req_file: Path, *, use_gpu: bool, cuda_major: int) -> list[str]:
    """Build pip package specifiers from FaceFusion's requirements.txt with CUDA ONNX support."""
    pkgs: list[str] = []
    onnx_version = "1.32.0"
    if req_file.exists():
        for raw_line in req_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("onnxruntime"):
                if "==" in line:
                    onnx_version = line.split("==", maxsplit=1)[1].strip()
                continue
            pkgs.append(line)

    if use_gpu and sys.platform != "darwin":
        if cuda_major >= 13:
            pkgs.extend(
                [
                    f"onnxruntime-gpu=={onnx_version}",
                    "nvidia-cuda-runtime",
                    "nvidia-cudnn-cu13",
                    "nvidia-cublas",
                    "nvidia-cufft",
                    "nvidia-curand",
                ]
            )
        else:
            pkgs.extend(
                [
                    "onnxruntime-gpu==1.24.4",
                    "nvidia-cuda-runtime-cu12",
                    "nvidia-cudnn-cu12",
                    "nvidia-cublas-cu12",
                    "nvidia-cufft-cu12",
                    "nvidia-curand-cu12",
                ]
            )
    else:
        pkgs.append(f"onnxruntime=={onnx_version}")
    return pkgs


def setup_facefusion(
    facefusion_dir: Path,
    venv_dir: Path = Path(".venvs/face"),
    *,
    use_gpu: bool = True,
    cuda_major: int | None = None,
    python_version: str = "3.12",
    repo_url: str = "https://github.com/facefusion/facefusion.git",
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> tuple[Path, Path]:
    """Clone FaceFusion into `facefusion_dir` and provision an isolated `uv` virtualenv."""
    facefusion_dir.parent.mkdir(parents=True, exist_ok=True)
    if not (facefusion_dir / "facefusion.py").exists():
        runner(["git", "clone", "--depth", "1", repo_url, str(facefusion_dir)], log_path=log_path)

    python_path = venv_dir / "bin" / "python"
    installed_marker = venv_dir / ".facefusion-deps-installed"
    if not installed_marker.exists():
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        runner(
            ["uv", "venv", "--allow-existing", "--python", python_version, str(venv_dir)],
            log_path=log_path,
        )
        resolved_cuda = (
            cuda_major if cuda_major is not None else (detect_cuda_major_version() or 12)
        )
        pkgs = _parse_facefusion_requirements(
            facefusion_dir / "requirements.txt",
            use_gpu=use_gpu,
            cuda_major=resolved_cuda,
        )
        pip_env = _build_pip_env()
        pip_kwargs: dict[str, object] = {"log_path": log_path}
        if pip_env is not None:
            pip_kwargs["env"] = pip_env
        runner(
            ["uv", "pip", "install", "--python", str(python_path), *pkgs],
            **pip_kwargs,
        )
        if venv_dir.exists():
            installed_marker.write_text("ok\n", encoding="utf-8")

    if venv_dir.exists() and (venv_dir / "bin").exists():
        ensure_modern_ffmpeg(venv_dir / "bin")

    return facefusion_dir, python_path
