"""FaceFusion headless CLI wrapper for face validation and GPU video face swapping."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from michael_bubblai.bootstrap import detect_best_gpu_index, detect_gpu_name, has_nvenc_encoder


class FaceEngineError(RuntimeError):
    """Raised when FaceFusion setup, photo validation, or video face swapping fails."""


class FaceValidationResult(BaseModel):
    """Per-profile validation summary produced from user-submitted reference face photos."""

    valid_photos: list[Path] = Field(default_factory=list)
    rejected_photos: list[Path] = Field(default_factory=list)


class FaceSwapConfig(BaseModel):
    """Configuration for FaceFusion headless video face swapping."""

    swapper_model: str = Field(default="hyperswap_1a_256")
    pixel_boost: str = Field(default="512x512")
    swapper_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    enhancer_enabled: bool = Field(default=True)
    enhancer_model: str = Field(default="gfpgan_1.4")
    enhancer_blend: int = Field(default=80, ge=0, le=100)
    selector_mode: Literal["many", "one", "reference"] = Field(default="many")
    occluder_model: str = Field(default="xseg_2")
    mask_types: list[str] = Field(default_factory=lambda: ["box", "occlusion"])
    execution_providers: list[str] | None = Field(default=None)
    execution_device_id: str | None = Field(default=None)
    execution_thread_count: int = Field(default=16, ge=1, le=32)
    video_memory_strategy: Literal["strict", "moderate", "tolerant"] = Field(default="tolerant")
    workflow_strategy: Literal["memory", "disk"] = Field(default="memory")
    output_video_encoder: str | None = Field(default=None)
    output_video_preset: str = Field(default="fast")
    output_video_quality: int = Field(default=85, ge=0, le=100)


class FaceFusionBackend(Protocol):
    """Protocol for running FaceFusion headlessly."""

    @property
    def facefusion_dir(self) -> Path: ...

    def run_headless(
        self,
        args: list[str],
        *,
        log_path: Path | None = None,
    ) -> None: ...

    def validate_photos(
        self,
        photo_paths: list[Path],
        *,
        log_path: Path | None = None,
    ) -> FaceValidationResult: ...


_VALIDATE_FACES_SCRIPT = """
import json, sys
from pathlib import Path
from facefusion import (
    face_classifier,
    face_detector,
    face_landmarker,
    face_recognizer,
    state_manager,
)
from facefusion.face_creator import get_static_faces
from facefusion.vision import read_static_image

state_manager.init_item('face_detector_model', 'yolo_face')
state_manager.init_item('face_detector_size', '640x640')
state_manager.init_item('face_detector_margin', [0, 0, 0, 0])
state_manager.init_item('face_detector_angles', [0])
state_manager.init_item('face_detector_score', 0.5)
state_manager.init_item('face_landmarker_model', '2dfan4')
state_manager.init_item('face_landmarker_score', 0.5)
state_manager.init_item('download_providers', ['github', 'huggingface'])
state_manager.init_item('download_scope', 'lite')
state_manager.init_item('execution_providers', ['cpu'])
state_manager.init_item('execution_device_ids', [0])
state_manager.init_item('execution_thread_count', 4)
state_manager.init_item('video_memory_strategy', 'moderate')

for mod in (face_classifier, face_detector, face_landmarker, face_recognizer):
    mod.pre_check()

valid = []
rejected = []
for raw_path in sys.argv[1:]:
    frame = read_static_image(raw_path)
    faces = get_static_faces([frame]) if frame is not None else []
    if faces:
        valid.append(raw_path)
    else:
        rejected.append(raw_path)

print("FACE_VALIDATION_JSON=" + json.dumps({"valid": valid, "rejected": rejected}), flush=True)
""".strip()


def _collect_nvidia_lib_dirs(python_executable: Path) -> list[str]:
    """Locate pip-installed `nvidia/*/lib` directories inside the FaceFusion virtualenv."""
    venv_root = python_executable.parent.parent
    lib_dirs: list[str] = []
    for candidate in sorted(venv_root.glob("lib/python*/site-packages/nvidia/*/lib")):
        if candidate.is_dir():
            lib_dirs.append(str(candidate))
    return lib_dirs


def _should_emit_line(
    line: str, *, last_ts: float, now: float, interval: float
) -> tuple[bool, float]:
    stripped = line.strip()
    if not stripped:
        return False, last_ts
    is_progress = "%|" in stripped or "frame/s" in stripped or "it/s" in stripped
    if is_progress:
        if "100%|" in stripped or (now - last_ts) >= interval:
            return True, now
        return False, last_ts
    return True, last_ts


class SubprocessFaceFusionBackend:
    """Executes FaceFusion's `facefusion.py` safely via subprocess argument lists."""

    def __init__(
        self,
        *,
        facefusion_dir: Path,
        python_executable: Path | None = None,
        stream_output: bool = False,
        progress_interval_seconds: float = 5.0,
        output_sink: Callable[[str], None] | None = None,
    ) -> None:
        self._facefusion_dir = facefusion_dir.expanduser().resolve()
        self._python_executable = python_executable
        self._stream_output = stream_output
        self._progress_interval = progress_interval_seconds
        self._output_sink = output_sink or (lambda text: print(text, flush=True))

    @property
    def facefusion_dir(self) -> Path:
        return self._facefusion_dir

    def _resolve_python(self) -> Path:
        if self._python_executable is not None:
            return Path(os.path.abspath(self._python_executable))
        isolated_venv = Path(".venvs/face/bin/python")
        if isolated_venv.exists():
            return Path(os.path.abspath(isolated_venv))
        return Path(sys.executable)

    def _build_env(self, python_exe: Path) -> dict[str, str]:
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUNBUFFERED"] = "1"
        venv_bin = str(python_exe.parent)
        existing_path = env.get("PATH", "")
        env["PATH"] = f"{venv_bin}:{existing_path}" if existing_path else venv_bin
        nvidia_libs = _collect_nvidia_lib_dirs(python_exe)
        if nvidia_libs:
            existing = env.get("LD_LIBRARY_PATH", "")
            parts = nvidia_libs + ([existing] if existing else [])
            env["LD_LIBRARY_PATH"] = ":".join(parts)
        return env

    def _run_streaming(self, cmd: list[str], *, env: dict[str, str]) -> tuple[int, str]:
        proc = subprocess.Popen(
            cmd,
            cwd=str(self._facefusion_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        assert proc.stdout is not None
        chunks: list[str] = []
        pending = ""
        last_ts = 0.0
        while True:
            raw = proc.stdout.read(1024)
            if not raw:
                break
            text = raw.decode("utf-8", errors="replace")
            chunks.append(text)
            pending += text
            while "\n" in pending or "\r" in pending:
                nl = pending.find("\n")
                cr = pending.find("\r")
                sep_idx = min(i for i in (nl, cr) if i != -1)
                segment = pending[:sep_idx]
                pending = pending[sep_idx + 1 :]
                emit, last_ts = _should_emit_line(
                    segment,
                    last_ts=last_ts,
                    now=time.monotonic(),
                    interval=self._progress_interval,
                )
                if emit:
                    self._output_sink(segment.strip())
        if pending.strip():
            self._output_sink(pending.strip())
        return proc.wait(), "".join(chunks)

    def _write_log(
        self,
        log_path: Path | None,
        cmd: list[str],
        stdout_text: str,
        stderr_text: str,
    ) -> None:
        if log_path is None:
            return
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"$ {' '.join(cmd)}\n")
            if stdout_text:
                fh.write(stdout_text)
                if not stdout_text.endswith("\n"):
                    fh.write("\n")
            if stderr_text:
                fh.write(stderr_text)
                if not stderr_text.endswith("\n"):
                    fh.write("\n")

    def run_headless(
        self,
        args: list[str],
        *,
        log_path: Path | None = None,
    ) -> None:
        entry_py = self._facefusion_dir / "facefusion.py"
        if not entry_py.exists():
            raise FaceEngineError(
                f"FaceFusion entry script not found at {entry_py}. "
                "Run setup_facefusion() before running face swapping."
            )

        python_exe = self._resolve_python()
        cmd = [str(python_exe), str(entry_py), "headless-run", *args]
        env = self._build_env(python_exe)

        if self._stream_output:
            returncode, combined_out = self._run_streaming(cmd, env=env)
            stdout_text = combined_out
            stderr_text = ""
        else:
            proc = subprocess.run(
                cmd,
                cwd=str(self._facefusion_dir),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            returncode = proc.returncode
            stdout_text = proc.stdout or ""
            stderr_text = proc.stderr or ""

        self._write_log(log_path, cmd, stdout_text, stderr_text)
        if returncode != 0:
            tail = (stderr_text or stdout_text).strip()[-800:]
            raise FaceEngineError(
                f"FaceFusion `headless-run` failed with exit code {returncode}: {tail}"
            )

    def validate_photos(
        self,
        photo_paths: list[Path],
        *,
        log_path: Path | None = None,
    ) -> FaceValidationResult:
        entry_py = self._facefusion_dir / "facefusion.py"
        if not entry_py.exists():
            raise FaceEngineError(
                f"FaceFusion entry script not found at {entry_py}. "
                "Run setup_facefusion() before validating face photos."
            )
        if not photo_paths:
            return FaceValidationResult()

        python_exe = self._resolve_python()
        cmd = [str(python_exe), "-c", _VALIDATE_FACES_SCRIPT, *[str(p) for p in photo_paths]]
        env = self._build_env(python_exe)
        proc = subprocess.run(
            cmd,
            cwd=str(self._facefusion_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        stdout_text = proc.stdout or ""
        stderr_text = proc.stderr or ""
        self._write_log(log_path, cmd, stdout_text, stderr_text)
        if proc.returncode != 0:
            tail = (stderr_text or stdout_text).strip()[-800:]
            raise FaceEngineError(
                f"Face photo validation failed with exit code {proc.returncode}: {tail}"
            )

        marker = "FACE_VALIDATION_JSON="
        payload_line = next(
            (
                line[len(marker) :]
                for line in reversed(stdout_text.splitlines())
                if line.startswith(marker)
            ),
            None,
        )
        if payload_line is None:
            raise FaceEngineError("Face photo validation produced no structured result.")
        parsed = json.loads(payload_line)
        return FaceValidationResult(
            valid_photos=[Path(p) for p in parsed.get("valid", [])],
            rejected_photos=[Path(p) for p in parsed.get("rejected", [])],
        )


def resolve_execution_settings(config: FaceSwapConfig) -> tuple[list[str], str, str]:
    """Resolve execution providers, GPU device ID, and video encoder with safe fallbacks."""
    has_gpu = detect_gpu_name() is not None
    providers = config.execution_providers or (["cuda"] if has_gpu else ["cpu"])
    device_id = (
        config.execution_device_id
        if config.execution_device_id is not None
        else (detect_best_gpu_index() if has_gpu else "0")
    )
    if config.output_video_encoder is not None:
        encoder = config.output_video_encoder
    else:
        encoder = "h264_nvenc" if (has_gpu and has_nvenc_encoder()) else "libx264"
    return providers, device_id, encoder


class FaceSwapper:
    """High-level orchestrator for FaceFusion multi-photo video face swapping."""

    def __init__(self, backend: FaceFusionBackend) -> None:
        self.backend = backend

    def validate_source_photos(
        self,
        photo_paths: list[Path],
        *,
        log_path: Path | None = None,
    ) -> FaceValidationResult:
        """Verify that user-submitted photos contain detectable faces."""
        return self.backend.validate_photos(photo_paths, log_path=log_path)

    def build_headless_args(
        self,
        source_photos: list[Path],
        target_video: Path,
        output_video: Path,
        *,
        config: FaceSwapConfig,
        work_dir: Path,
        providers: list[str],
        device_id: str,
        encoder: str,
    ) -> list[str]:
        """Construct FaceFusion `headless-run` CLI arguments."""
        temp_dir = work_dir / "temp"
        jobs_dir = work_dir / "jobs"
        temp_dir.mkdir(parents=True, exist_ok=True)
        jobs_dir.mkdir(parents=True, exist_ok=True)

        processors = ["face_swapper"]
        if config.enhancer_enabled:
            processors.append("face_enhancer")

        args: list[str] = [
            "--source-paths",
            *[str(p) for p in source_photos],
            "--target-path",
            str(target_video),
            "--output-path",
            str(output_video),
            "--temp-path",
            str(temp_dir),
            "--jobs-path",
            str(jobs_dir),
            "--processors",
            *processors,
            "--face-swapper-model",
            config.swapper_model,
            "--face-swapper-pixel-boost",
            config.pixel_boost,
            "--face-swapper-weight",
            f"{config.swapper_weight:.2f}",
            "--face-selector-mode",
            config.selector_mode,
            "--face-occluder-model",
            config.occluder_model,
            "--face-mask-types",
            *config.mask_types,
            "--workflow-strategy",
            config.workflow_strategy,
            "--execution-providers",
            *providers,
            "--execution-device-ids",
            str(device_id),
            "--execution-thread-count",
            str(config.execution_thread_count),
            "--video-memory-strategy",
            config.video_memory_strategy,
            "--output-video-encoder",
            encoder,
            "--output-video-preset",
            config.output_video_preset,
            "--output-video-quality",
            str(config.output_video_quality),
            "--log-level",
            "info",
        ]
        if config.enhancer_enabled:
            args.extend(
                [
                    "--face-enhancer-model",
                    config.enhancer_model,
                    "--face-enhancer-blend",
                    str(config.enhancer_blend),
                ]
            )
        return args

    def swap_video(
        self,
        source_photos: list[Path],
        target_video: Path,
        output_video: Path,
        *,
        config: FaceSwapConfig | None = None,
        work_dir: Path | None = None,
        log_path: Path | None = None,
    ) -> Path:
        """Swap faces in `target_video` using averaged identity from `source_photos`."""
        if output_video.exists() and output_video.stat().st_size > 0:
            return output_video
        if not source_photos:
            raise ValueError("Provide at least one reference face photo for face swapping.")
        for photo in source_photos:
            if not photo.exists():
                raise FileNotFoundError(f"Reference face photo not found: {photo}")
        if not target_video.exists():
            raise FileNotFoundError(f"Target video not found: {target_video}")

        cfg = config or FaceSwapConfig()
        output_video.parent.mkdir(parents=True, exist_ok=True)
        resolved_work_dir = work_dir or (output_video.parent / "_facefusion_work")
        providers, device_id, encoder = resolve_execution_settings(cfg)

        args = self.build_headless_args(
            source_photos,
            target_video,
            output_video,
            config=cfg,
            work_dir=resolved_work_dir,
            providers=providers,
            device_id=device_id,
            encoder=encoder,
        )
        try:
            self.backend.run_headless(args, log_path=log_path)
        except FaceEngineError:
            # Automatic fallback to software x264 if NVENC failed on a codec/driver mismatch.
            if encoder == "h264_nvenc":
                fallback_args = self.build_headless_args(
                    source_photos,
                    target_video,
                    output_video,
                    config=cfg,
                    work_dir=resolved_work_dir,
                    providers=providers,
                    device_id=device_id,
                    encoder="libx264",
                )
                self.backend.run_headless(fallback_args, log_path=log_path)
            else:
                raise

        if not output_video.exists() or output_video.stat().st_size == 0:
            raise FaceEngineError(f"FaceFusion finished without writing {output_video}.")
        return output_video
