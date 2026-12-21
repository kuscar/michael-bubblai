"""Unit tests for FaceFusion headless backend, argument builder, and bootstrap setup."""

import json
import subprocess
from pathlib import Path

import pytest

from michael_bubblai.bootstrap import setup_facefusion
from michael_bubblai.face_engine import (
    FaceEngineError,
    FaceSwapConfig,
    FaceSwapper,
    FaceValidationResult,
    SubprocessFaceFusionBackend,
)


class _RecordingFaceBackend:
    def __init__(self, ff_dir: Path, *, fail_nvenc: bool = False) -> None:
        self._ff_dir = ff_dir
        self.fail_nvenc = fail_nvenc
        self.calls: list[list[str]] = []

    @property
    def facefusion_dir(self) -> Path:
        return self._ff_dir

    def run_headless(self, args: list[str], *, log_path: Path | None = None) -> None:
        self.calls.append(list(args))
        encoder = args[args.index("--output-video-encoder") + 1]
        if self.fail_nvenc and encoder == "h264_nvenc":
            raise FaceEngineError("Simulated NVENC unavailable")
        out_path = Path(args[args.index("--output-path") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"swapped-mp4")

    def validate_photos(
        self, photo_paths: list[Path], *, log_path: Path | None = None
    ) -> FaceValidationResult:
        return FaceValidationResult(valid_photos=photo_paths, rejected_photos=[])


def test_face_swapper_args_resume_and_nvenc_fallback(tmp_path: Path) -> None:
    photo1 = tmp_path / "p1.png"
    photo2 = tmp_path / "p2.png"
    target = tmp_path / "video_only.mp4"
    photo1.write_bytes(b"png1")
    photo2.write_bytes(b"png2")
    target.write_bytes(b"mp4")

    backend = _RecordingFaceBackend(tmp_path / "facefusion", fail_nvenc=True)
    swapper = FaceSwapper(backend)

    cfg = FaceSwapConfig(
        swapper_model="hyperswap_1a_256",
        pixel_boost="512x512",
        enhancer_enabled=True,
        enhancer_model="gfpgan_1.4",
        selector_mode="many",
        execution_providers=["cuda"],
        execution_device_id="1",
        output_video_encoder="h264_nvenc",
    )
    out = tmp_path / "swapped.mp4"
    result = swapper.swap_video([photo1, photo2], target, out, config=cfg, work_dir=tmp_path / "w")
    assert result == out
    assert out.exists()
    # First attempt used h264_nvenc and failed; second attempt fell back cleanly to libx264.
    assert len(backend.calls) == 2
    first_args, second_args = backend.calls
    assert "--source-paths" in first_args
    assert str(photo1) in first_args and str(photo2) in first_args
    assert first_args[first_args.index("--face-selector-mode") + 1] == "many"
    assert first_args[first_args.index("--execution-device-ids") + 1] == "1"
    assert "face_enhancer" in first_args
    assert first_args[first_args.index("--output-video-encoder") + 1] == "h264_nvenc"
    assert second_args[second_args.index("--output-video-encoder") + 1] == "libx264"

    # Re-calling skips execution when output already exists and is non-empty.
    swapper.swap_video([photo1, photo2], target, out, config=cfg, work_dir=tmp_path / "w")
    assert len(backend.calls) == 2


def test_face_swapper_without_enhancer_omits_enhancer_flags(tmp_path: Path) -> None:
    photo = tmp_path / "p1.png"
    target = tmp_path / "video_only.mp4"
    photo.write_bytes(b"png")
    target.write_bytes(b"mp4")

    backend = _RecordingFaceBackend(tmp_path / "facefusion")
    swapper = FaceSwapper(backend)
    cfg = FaceSwapConfig(
        enhancer_enabled=False,
        execution_providers=["cpu"],
        execution_device_id="0",
        output_video_encoder="libx264",
    )
    out = tmp_path / "swapped.mp4"
    swapper.swap_video([photo], target, out, config=cfg, work_dir=tmp_path / "w")
    args = backend.calls[0]
    assert "face_enhancer" not in args
    assert "--face-enhancer-model" not in args


def test_subprocess_facefusion_validate_photos_and_nvidia_ld_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ff_dir = tmp_path / "facefusion"
    ff_dir.mkdir()
    (ff_dir / "facefusion.py").write_text("# entry", encoding="utf-8")

    venv_py = tmp_path / "venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("", encoding="utf-8")
    cudnn_lib = (
        tmp_path / "venv" / "lib" / "python3.11" / "site-packages" / "nvidia" / "cudnn" / "lib"
    )
    cudnn_lib.mkdir(parents=True)

    p_good = tmp_path / "good.png"
    p_bad = tmp_path / "bad.png"
    p_good.write_bytes(b"good")
    p_bad.write_bytes(b"bad")

    captured_env: dict[str, str] = {}

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal captured_env
        captured_env = dict(kwargs.get("env", {}))  # type: ignore[arg-type]
        payload = json.dumps({"valid": [str(p_good)], "rejected": [str(p_bad)]})
        return subprocess.CompletedProcess(
            cmd, 0, stdout=f"info line\nFACE_VALIDATION_JSON={payload}\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    backend = SubprocessFaceFusionBackend(facefusion_dir=ff_dir, python_executable=venv_py)
    res = backend.validate_photos([p_good, p_bad])
    assert res.valid_photos == [p_good]
    assert res.rejected_photos == [p_bad]
    assert str(cudnn_lib) in captured_env.get("LD_LIBRARY_PATH", "")


def test_setup_facefusion_selects_cuda_packages(tmp_path: Path) -> None:
    cmds: list[list[str]] = []

    def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        if cmd[:2] == ["git", "clone"]:
            target = Path(cmd[-1])
            target.mkdir(parents=True, exist_ok=True)
            (target / "facefusion.py").write_text("# ff", encoding="utf-8")
            (target / "requirements.txt").write_text(
                "numpy==2.5.5\nonnxruntime==1.32.0\n", encoding="utf-8"
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    ff_dir = tmp_path / "cache" / "facefusion"
    venv_dir = tmp_path / ".venvs" / "face"
    cloned, py_exe = setup_facefusion(
        ff_dir, venv_dir, use_gpu=True, cuda_major=13, runner=fake_runner
    )
    assert cloned == ff_dir
    assert py_exe == venv_dir / "bin" / "python"
    pip_cmd = next(c for c in cmds if c[:3] == ["uv", "pip", "install"])
    assert "onnxruntime-gpu==1.32.0" in pip_cmd
    assert "nvidia-cudnn-cu13" in pip_cmd
    assert "onnxruntime==1.32.0" not in pip_cmd
