"""Tests for Applio / RVC v2 training, FAISS indexing, and chunked inference."""

import subprocess
from pathlib import Path

import pytest

from michael_bubblai.rvc_engine import (
    RvcEngineError,
    RvcInferenceConfig,
    RvcTrainingConfig,
    SubprocessApplioBackend,
    VoiceConverter,
    VoiceTrainer,
)


class FakeApplioBackend:
    """Mock Applio backend recording subcommands and producing fake checkpoints/audio."""

    def __init__(self, applio_dir: Path) -> None:
        self._applio_dir = applio_dir
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def applio_dir(self) -> Path:
        return self._applio_dir

    def run_core(
        self,
        subcommand: str,
        args: list[str],
        *,
        log_path: Path | None = None,
    ) -> None:
        self.calls.append((subcommand, args))
        if subcommand == "train":
            model_name = args[args.index("--model-name") + 1]
            logs_dir = self._applio_dir / "logs" / model_name
            logs_dir.mkdir(parents=True, exist_ok=True)
            (logs_dir / f"{model_name}_150e.pth").write_bytes(b"pth-weights")
        elif subcommand == "index":
            model_name = args[args.index("--model-name") + 1]
            logs_dir = self._applio_dir / "logs" / model_name
            logs_dir.mkdir(parents=True, exist_ok=True)
            (logs_dir / f"added_IVF128_Flat_{model_name}.index").write_bytes(b"faiss-index")
        elif subcommand == "infer":
            out_path = Path(args[args.index("--output-path") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"cloned-wav")


def test_voice_trainer_runs_full_pipeline_and_exports_artifacts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "clip1.wav").write_bytes(b"wav")
    model_dir = tmp_path / "model"

    backend = FakeApplioBackend(tmp_path / "applio")
    trainer = VoiceTrainer(backend)
    artifacts = trainer.train(
        "crooner",
        raw_dir,
        model_dir,
        config=RvcTrainingConfig(
            epochs=50, batch_size=4, sample_rate=40000, gpu="1", cache_data_in_gpu=True
        ),
    )

    assert [cmd for cmd, _ in backend.calls] == ["preprocess", "extract", "train", "index"]
    extract_args = backend.calls[1][1]
    assert "--model-name" in extract_args and "--gpu" in extract_args
    train_args = backend.calls[2][1]
    assert "--cache-data-in-gpu" in train_args and train_args[train_args.index("--gpu") + 1] == "1"
    assert artifacts.pth_path == model_dir / "crooner.pth"
    assert artifacts.index_path == model_dir / "crooner.index"
    assert artifacts.pth_path.exists()
    assert artifacts.index_path.exists()


def test_voice_converter_converts_and_skips_completed_chunks(tmp_path: Path) -> None:
    pth = tmp_path / "crooner.pth"
    index = tmp_path / "crooner.index"
    lead = tmp_path / "lead.wav"
    out = tmp_path / "cloned.wav"
    for p in (pth, index, lead):
        p.write_bytes(b"data")

    backend = FakeApplioBackend(tmp_path / "applio")
    converter = VoiceConverter(backend)

    result = converter.convert_chunk(
        lead,
        out,
        pth_path=pth,
        index_path=index,
        config=RvcInferenceConfig(pitch=2, index_rate=0.75, protect=0.3),
    )
    assert result == out and out.exists()
    infer_args = backend.calls[0][1]
    assert "--volume-envelope" in infer_args
    assert "--input-path" in infer_args and "--output-path" in infer_args

    # Calling again skips inference when output chunk already exists
    converter.convert_chunk(lead, out, pth_path=pth, index_path=index)
    assert len(backend.calls) == 1


def test_subprocess_applio_backend_errors_clearly_when_missing(tmp_path: Path) -> None:
    backend = SubprocessApplioBackend(applio_dir=tmp_path / "missing_applio")
    with pytest.raises(RvcEngineError, match="core.py not found"):
        backend.run_core("infer", [])


def test_subprocess_applio_backend_detects_soft_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    applio_dir = tmp_path / "applio"
    applio_dir.mkdir()
    (applio_dir / "core.py").write_text("# stub", encoding="utf-8")

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="Preprocessing failed for model demo. Please check the console logs.",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    backend = SubprocessApplioBackend(applio_dir=applio_dir)
    with pytest.raises(RvcEngineError, match="Preprocessing failed"):
        backend.run_core("preprocess", ["--model-name", "demo"])


def test_subprocess_applio_backend_preserves_venv_python_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_python = tmp_path / "base_python"
    base_python.write_text("#!/bin/sh\n", encoding="utf-8")
    venv_python = tmp_path / ".venvs" / "rvc" / "bin" / "python"
    venv_python.parent.mkdir(parents=True, exist_ok=True)
    venv_python.symlink_to(base_python)

    monkeypatch.chdir(tmp_path)
    backend = SubprocessApplioBackend(applio_dir=tmp_path / "applio")
    assert backend._resolve_python() == venv_python


def test_subprocess_applio_backend_forces_agg_mplbackend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    applio_dir = tmp_path / "applio"
    applio_dir.mkdir()
    (applio_dir / "core.py").write_text("# stub", encoding="utf-8")
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")

    captured_env: dict[str, str] = {}

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        env = kwargs.get("env")
        if isinstance(env, dict):
            captured_env.update(env)
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    backend = SubprocessApplioBackend(applio_dir=applio_dir)
    backend.run_core("train", ["--model-name", "demo"])
    assert captured_env.get("MPLBACKEND") == "Agg"


def test_subprocess_applio_backend_streams_epoch_progress(tmp_path: Path) -> None:
    import sys

    applio_dir = tmp_path / "applio"
    applio_dir.mkdir()
    (applio_dir / "core.py").write_text(
        "import sys\n"
        "print('Starting training...', flush=True)\n"
        "sys.stdout.write('epoch=1 | step=1 | 50%|#####     | batch=1/2\\r')\n"
        "sys.stdout.write('epoch=1 | step=2 | 100%|##########| batch=2/2\\n')\n"
        "sys.stdout.write('epoch=2 | step=3 | 50%|#####     | batch=1/2\\n')\n",
        encoding="utf-8",
    )
    emitted: list[str] = []
    log_path = tmp_path / "train.log"
    backend = SubprocessApplioBackend(
        applio_dir=applio_dir,
        python_executable=Path(sys.executable),
        stream_output=True,
        progress_interval_seconds=60.0,
        output_sink=emitted.append,
    )
    backend.run_core("train", ["--model-name", "demo"], log_path=log_path)

    assert any("Starting training..." in line for line in emitted)
    assert any("epoch=1" in line and "100%|" in line for line in emitted)
    assert any("epoch=2" in line for line in emitted)
    assert "epoch=2" in log_path.read_text(encoding="utf-8")
