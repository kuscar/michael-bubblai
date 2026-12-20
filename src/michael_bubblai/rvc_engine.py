"""Applio / RVC v2 training, FAISS indexing, and singing voice conversion wrappers."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field


class RvcEngineError(RuntimeError):
    """Raised when Applio / RVC v2 setup or execution fails."""


class RvcTrainingConfig(BaseModel):
    """Configuration for RVC v2 dataset preprocessing, training, and indexing."""

    sample_rate: int = Field(default=40000)
    epochs: int = Field(default=150, ge=1, le=2000)
    batch_size: int = Field(default=8, ge=1, le=64)
    save_every_epoch: int = Field(default=25, ge=1, le=500)
    f0_method: str = Field(default="rmvpe")
    embedder_model: str = Field(default="contentvec")
    cpu_threads: int = Field(default=4, ge=1, le=64)
    gpu: str = Field(default="0")


class RvcInferenceConfig(BaseModel):
    """Configuration for singing voice conversion inference."""

    pitch: int = Field(default=0, ge=-24, le=24)
    f0_method: str = Field(default="rmvpe")
    index_rate: float = Field(default=0.7, ge=0.0, le=1.0)
    rms_mix_rate: float = Field(default=0.25, ge=0.0, le=1.0)
    protect: float = Field(default=0.33, ge=0.0, le=0.5)
    embedder_model: str = Field(default="contentvec")


class TrainedModelArtifacts(BaseModel):
    """Trained RVC v2 weights and FAISS index paths."""

    pth_path: Path
    index_path: Path


class ApplioBackend(Protocol):
    """Protocol for running Applio CLI subcommands headlessly."""

    @property
    def applio_dir(self) -> Path: ...

    def run_core(
        self,
        subcommand: str,
        args: list[str],
        *,
        log_path: Path | None = None,
    ) -> None: ...


class SubprocessApplioBackend:
    """Executes Applio's `core.py` safely via subprocess argument lists."""

    def __init__(
        self,
        *,
        applio_dir: Path,
        python_executable: Path | None = None,
    ) -> None:
        self._applio_dir = applio_dir.expanduser().resolve()
        self._python_executable = python_executable

    @property
    def applio_dir(self) -> Path:
        return self._applio_dir

    def _resolve_python(self) -> Path:
        if self._python_executable is not None:
            return Path(os.path.abspath(self._python_executable))
        isolated_venv = Path(".venvs/rvc/bin/python")
        if isolated_venv.exists():
            return Path(os.path.abspath(isolated_venv))
        return Path(sys.executable)

    def run_core(
        self,
        subcommand: str,
        args: list[str],
        *,
        log_path: Path | None = None,
    ) -> None:
        core_py = self._applio_dir / "core.py"
        if not core_py.exists():
            raise RvcEngineError(
                f"Applio core.py not found at {core_py}. Run the notebook setup cell to "
                "clone/install Applio into the cache directory."
            )

        python_exe = self._resolve_python()
        cmd = [str(python_exe), str(core_py), subcommand, *args]
        env = os.environ.copy()
        env["APPLIO_ROOT"] = str(self._applio_dir)
        env["APPLIO_LOGS_DIR"] = str(self._applio_dir / "logs")
        env["MPLBACKEND"] = "Agg"
        if sys.platform == "darwin":
            env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        proc = subprocess.run(
            cmd,
            cwd=str(self._applio_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"$ {' '.join(cmd)}\n")
                if proc.stdout:
                    fh.write(proc.stdout)
                    if not proc.stdout.endswith("\n"):
                        fh.write("\n")
                if proc.stderr:
                    fh.write(proc.stderr)
                    if not proc.stderr.endswith("\n"):
                        fh.write("\n")

        combined_lower = (proc.stdout or "").lower()
        soft_failure = any(
            marker in combined_lower
            for marker in (
                "preprocessing failed for model",
                "feature extraction failed for model",
                "training failed for model",
                "index generation failed for model",
            )
        )
        if proc.returncode != 0 or soft_failure:
            tail = (proc.stderr or proc.stdout or "").strip()[-800:]
            raise RvcEngineError(
                f"Applio `{subcommand}` failed with exit code {proc.returncode}: {tail}"
            )


def _collect_trained_artifacts(
    applio_dir: Path,
    voice_id: str,
    model_dir: Path,
) -> TrainedModelArtifacts:
    """Locate `.pth` and `.index` produced by Applio under `logs/<voice_id>` and export them."""
    model_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = applio_dir / "logs" / voice_id

    pth_candidates = sorted(
        list(logs_dir.glob(f"{voice_id}*.pth")) + list(logs_dir.glob("*.pth")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    # Exclude generator/discriminator base checkpoints (`G_*.pth` / `D_*.pth`) when final exists
    final_pth = next(
        (p for p in pth_candidates if not p.name.startswith(("G_", "D_", "f0G", "f0D"))),
        pth_candidates[0] if pth_candidates else None,
    )
    if final_pth is None or not final_pth.exists():
        raise RvcEngineError(f"No trained .pth checkpoint found under {logs_dir}.")

    index_candidates = sorted(
        list(logs_dir.glob("added_*.index")) + list(logs_dir.glob("*.index")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not index_candidates:
        raise RvcEngineError(f"No FAISS .index file found under {logs_dir}.")

    dest_pth = model_dir / f"{voice_id}.pth"
    dest_index = model_dir / f"{voice_id}.index"
    shutil.copy2(final_pth, dest_pth)
    shutil.copy2(index_candidates[0], dest_index)
    return TrainedModelArtifacts(pth_path=dest_pth, index_path=dest_index)


class VoiceTrainer:
    """Orchestrates RVC v2 preprocessing, RMVPE/ContentVec extraction, training, and indexing."""

    def __init__(self, backend: ApplioBackend) -> None:
        self.backend = backend

    def train(
        self,
        voice_id: str,
        raw_clips_dir: Path,
        model_dir: Path,
        *,
        config: RvcTrainingConfig | None = None,
        log_path: Path | None = None,
    ) -> TrainedModelArtifacts:
        cfg = config or RvcTrainingConfig()
        wav_clips = sorted(raw_clips_dir.glob("*.wav"))
        if not wav_clips:
            raise ValueError(f"No prepared WAV clips found in {raw_clips_dir}.")

        self.backend.run_core(
            "preprocess",
            [
                "--model-name",
                voice_id,
                "--dataset-path",
                str(raw_clips_dir),
                "--sample-rate",
                str(cfg.sample_rate),
                "--cpu-cores",
                str(cfg.cpu_threads),
            ],
            log_path=log_path,
        )

        self.backend.run_core(
            "extract",
            [
                "--model-name",
                voice_id,
                "--f0-method",
                cfg.f0_method,
                "--sample-rate",
                str(cfg.sample_rate),
                "--cpu-cores",
                str(cfg.cpu_threads),
                "--gpu",
                cfg.gpu,
                "--embedder-model",
                cfg.embedder_model,
            ],
            log_path=log_path,
        )

        self.backend.run_core(
            "train",
            [
                "--model-name",
                voice_id,
                "--save-every-epoch",
                str(cfg.save_every_epoch),
                "--total-epoch",
                str(cfg.epochs),
                "--batch-size",
                str(cfg.batch_size),
                "--sample-rate",
                str(cfg.sample_rate),
                "--gpu",
                cfg.gpu,
            ],
            log_path=log_path,
        )

        self.backend.run_core(
            "index",
            [
                "--model-name",
                voice_id,
                "--index-algorithm",
                "Auto",
            ],
            log_path=log_path,
        )

        return _collect_trained_artifacts(self.backend.applio_dir, voice_id, model_dir)


class VoiceConverter:
    """Runs RVC v2 singing voice conversion inference on isolated lead-vocal chunks."""

    def __init__(self, backend: ApplioBackend) -> None:
        self.backend = backend

    def convert_chunk(
        self,
        input_wav: Path,
        output_wav: Path,
        *,
        pth_path: Path,
        index_path: Path,
        config: RvcInferenceConfig | None = None,
        log_path: Path | None = None,
    ) -> Path:
        if output_wav.exists() and output_wav.stat().st_size > 0:
            return output_wav

        if not input_wav.exists():
            raise FileNotFoundError(f"Input lead vocal chunk not found: {input_wav}")
        if not pth_path.exists():
            raise FileNotFoundError(f"RVC model weights (.pth) not found: {pth_path}")
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index (.index) not found: {index_path}")

        cfg = config or RvcInferenceConfig()
        output_wav.parent.mkdir(parents=True, exist_ok=True)

        self.backend.run_core(
            "infer",
            [
                "--pitch",
                str(cfg.pitch),
                "--index-rate",
                f"{cfg.index_rate:.2f}",
                "--volume-envelope",
                f"{cfg.rms_mix_rate:.2f}",
                "--protect",
                f"{cfg.protect:.2f}",
                "--f0-method",
                cfg.f0_method,
                "--embedder-model",
                cfg.embedder_model,
                "--input-path",
                str(input_wav),
                "--output-path",
                str(output_wav),
                "--pth-path",
                str(pth_path),
                "--index-path",
                str(index_path),
                "--export-format",
                "WAV",
            ],
            log_path=log_path,
        )

        if not output_wav.exists() or output_wav.stat().st_size == 0:
            raise RvcEngineError(f"RVC inference finished without writing {output_wav}.")
        return output_wav
