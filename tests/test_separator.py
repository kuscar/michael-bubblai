"""Tests for two-stage lead-vocal separation and chunk resume caching."""

import subprocess
from pathlib import Path

from michael_bubblai.separator import SeparationError, StemSeparator


class FakeSeparationBackend:
    """Mock audio-separator backend writing deterministic WAV stem files."""

    def __init__(self, *, fail_models: set[str] | None = None) -> None:
        self.calls: list[tuple[Path, str]] = []
        self.fail_models = fail_models or set()

    def separate_file(
        self,
        input_audio: Path,
        output_dir: Path,
        *,
        model_filename: str,
        cache_dir: Path,
        log_path: Path | None = None,
    ) -> list[Path]:
        self.calls.append((input_audio, model_filename))
        if model_filename in self.fail_models:
            raise SeparationError(f"Simulated failure for {model_filename}")

        output_dir.mkdir(parents=True, exist_ok=True)
        vocals = output_dir / f"{input_audio.stem}_(Vocals)_{model_filename}.wav"
        inst = output_dir / f"{input_audio.stem}_(Instrumental)_{model_filename}.wav"
        vocals.write_bytes(b"vocals-data")
        inst.write_bytes(b"inst-data")
        return [vocals, inst]


def _ok_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")


def test_two_stage_lead_separation_and_resume_skip(tmp_path: Path) -> None:
    chunk_dir = tmp_path / "chunk_0000"
    chunk_wav = chunk_dir / "raw.wav"
    chunk_dir.mkdir(parents=True)
    chunk_wav.write_bytes(b"raw")

    backend = FakeSeparationBackend()
    separator = StemSeparator(cache_dir=tmp_path / "cache", backend=backend, runner=_ok_runner)

    result = separator.separate_chunk(chunk_wav, chunk_dir, isolate_lead_vocals=True)
    assert result.all_vocals_path.exists()
    assert result.instrumental_path.exists()
    assert result.lead_vocals_path.exists()
    assert result.backing_vocals_path is not None and result.backing_vocals_path.exists()
    assert len(backend.calls) == 2

    # Second run on same chunk resumes and skips both stages
    result2 = separator.separate_chunk(chunk_wav, chunk_dir, isolate_lead_vocals=True)
    assert result2 == result
    assert len(backend.calls) == 2


def test_separation_fallback_to_htdemucs_on_primary_failure(tmp_path: Path) -> None:
    chunk_dir = tmp_path / "chunk_0000"
    chunk_wav = chunk_dir / "raw.wav"
    chunk_dir.mkdir(parents=True)
    chunk_wav.write_bytes(b"raw")

    backend = FakeSeparationBackend(fail_models={"model_bs_roformer_ep_317_sdr_12.9755.ckpt"})
    separator = StemSeparator(cache_dir=tmp_path / "cache", backend=backend, runner=_ok_runner)

    result = separator.separate_chunk(chunk_wav, chunk_dir, isolate_lead_vocals=False)
    assert result.lead_vocals_path.exists()
    assert result.backing_vocals_path is None
    assert [m for _, m in backend.calls] == [
        "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "htdemucs_ft.yaml",
    ]
