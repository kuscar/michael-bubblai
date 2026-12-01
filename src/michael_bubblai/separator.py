"""Two-stage vocal separation (BS-RoFormer + lead/backing isolation) with chunk resume."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from michael_bubblai.media import CommandRunner, run_media_command


class SeparationError(RuntimeError):
    """Raised when audio-separator fails or expected stems are missing."""


class SeparationResult(BaseModel):
    """Canonical stem paths produced for a single audio chunk."""

    all_vocals_path: Path
    instrumental_path: Path
    lead_vocals_path: Path
    backing_vocals_path: Path | None = None


class SeparationBackend(Protocol):
    """Interface for running an audio-separator model on a single audio file."""

    def separate_file(
        self,
        input_audio: Path,
        output_dir: Path,
        *,
        model_filename: str,
        cache_dir: Path,
        log_path: Path | None = None,
    ) -> list[Path]: ...


class AudioSeparatorBackend:
    """Runs `audio-separator` either via an isolated venv CLI or in-process Python API."""

    def __init__(
        self,
        *,
        cli_executable: Path | None = None,
        runner: CommandRunner = run_media_command,
    ) -> None:
        self.cli_executable = cli_executable
        self.runner = runner

    def _resolve_cli(self) -> Path | None:
        if self.cli_executable is not None:
            return self.cli_executable
        venv_cli = Path(".venvs/sep/bin/audio-separator")
        if venv_cli.exists():
            return venv_cli
        return None

    def separate_file(
        self,
        input_audio: Path,
        output_dir: Path,
        *,
        model_filename: str,
        cache_dir: Path,
        log_path: Path | None = None,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)

        cli = self._resolve_cli()
        if cli is not None:
            cmd = [
                str(cli),
                str(input_audio),
                "--model_filename",
                model_filename,
                "--model_file_dir",
                str(cache_dir),
                "--output_dir",
                str(output_dir),
                "--output_format",
                "WAV",
            ]
            self.runner(cmd, log_path=log_path)
            return sorted(output_dir.glob("*.wav"))

        try:
            from audio_separator.separator import Separator  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SeparationError(
                "audio-separator is not installed. Run bootstrap/uv sync for the separator "
                "environment before running vocal separation."
            ) from exc

        sep = Separator(
            model_file_dir=str(cache_dir),
            output_dir=str(output_dir),
            output_format="WAV",
        )
        sep.load_model(model_filename=model_filename)
        outputs = sep.separate(str(input_audio))
        resolved: list[Path] = []
        for item in outputs:
            candidate = Path(item)
            if not candidate.is_absolute():
                candidate = output_dir / candidate
            resolved.append(candidate)
        return resolved


def _classify_two_stems(
    output_files: list[Path],
    *,
    vocal_keywords: tuple[str, ...] = ("vocal", "lead"),
    non_vocal_keywords: tuple[str, ...] = ("instrumental", "no_vocals", "backing", "other"),
) -> tuple[Path, list[Path]]:
    """Identify the primary vocal stem and remaining accompaniment stems from model outputs."""
    wavs = [p for p in output_files if p.exists() and p.stat().st_size > 0]
    if len(wavs) < 2:
        raise SeparationError(
            f"Expected at least 2 stem outputs from audio-separator, got: {output_files}"
        )

    vocal_stem: Path | None = None
    other_stems: list[Path] = []
    for path in wavs:
        lower = path.stem.lower()
        if any(k in lower for k in non_vocal_keywords):
            other_stems.append(path)
        elif vocal_stem is None and any(k in lower for k in vocal_keywords):
            vocal_stem = path
        else:
            other_stems.append(path)

    if vocal_stem is None:
        raise SeparationError(f"Could not locate vocal stem in outputs: {wavs}")
    if not other_stems:
        raise SeparationError(f"Could not locate instrumental/backing stem in outputs: {wavs}")

    return vocal_stem, other_stems


def _merge_stems_to_wav(
    stems: list[Path],
    dest_wav: Path,
    *,
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> Path:
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    if len(stems) == 1:
        shutil.move(str(stems[0]), str(dest_wav))
        return dest_wav

    cmd = ["ffmpeg", "-y"]
    for stem in stems:
        cmd.extend(["-i", str(stem)])
    inputs = "".join(f"[{i}:a]" for i in range(len(stems)))
    cmd.extend(
        [
            "-filter_complex",
            f"{inputs}amix=inputs={len(stems)}:duration=longest:normalize=0[out]",
            "-map",
            "[out]",
            "-acodec",
            "pcm_s16le",
            str(dest_wav),
        ]
    )
    runner(cmd, log_path=log_path)
    return dest_wav


class StemSeparator:
    """Two-stage resumable stem separator keeping backing vocals and ambient noise untouched."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        primary_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        fallback_model: str = "htdemucs_ft.yaml",
        karaoke_model: str = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        backend: SeparationBackend | None = None,
        runner: CommandRunner = run_media_command,
    ) -> None:
        self.cache_dir = cache_dir
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.karaoke_model = karaoke_model
        self.runner = runner
        self.backend: SeparationBackend = backend or AudioSeparatorBackend(runner=runner)

    def _run_with_fallback(
        self,
        input_audio: Path,
        stage_dir: Path,
        *,
        log_path: Path | None = None,
    ) -> list[Path]:
        try:
            return self.backend.separate_file(
                input_audio,
                stage_dir,
                model_filename=self.primary_model,
                cache_dir=self.cache_dir,
                log_path=log_path,
            )
        except (SeparationError, subprocess.SubprocessError, RuntimeError):
            if not self.fallback_model or self.fallback_model == self.primary_model:
                raise
            return self.backend.separate_file(
                input_audio,
                stage_dir,
                model_filename=self.fallback_model,
                cache_dir=self.cache_dir,
                log_path=log_path,
            )

    def separate_chunk(
        self,
        chunk_wav: Path,
        chunk_dir: Path,
        *,
        isolate_lead_vocals: bool = True,
        log_path: Path | None = None,
    ) -> SeparationResult:
        """Separate one chunk into instrumental, lead vocals, and optional backing vocals."""
        chunk_dir.mkdir(parents=True, exist_ok=True)
        all_vocals_path = chunk_dir / "all_vocals.wav"
        instrumental_path = chunk_dir / "instrumental.wav"
        lead_vocals_path = chunk_dir / "lead_vocals.wav"
        backing_vocals_path = chunk_dir / "backing_vocals.wav"

        # Stage 1: Vocals vs. Instrumental
        if not (
            all_vocals_path.exists()
            and all_vocals_path.stat().st_size > 0
            and instrumental_path.exists()
            and instrumental_path.stat().st_size > 0
        ):
            stage1_dir = chunk_dir / "_stage1"
            if stage1_dir.exists():
                shutil.rmtree(stage1_dir)
            outputs = self._run_with_fallback(chunk_wav, stage1_dir, log_path=log_path)
            vocal_stem, inst_stems = _classify_two_stems(outputs)
            shutil.move(str(vocal_stem), str(all_vocals_path))
            _merge_stems_to_wav(
                inst_stems, instrumental_path, log_path=log_path, runner=self.runner
            )
            shutil.rmtree(stage1_dir, ignore_errors=True)

        if not isolate_lead_vocals:
            if not (lead_vocals_path.exists() and lead_vocals_path.stat().st_size > 0):
                shutil.copy2(all_vocals_path, lead_vocals_path)
            return SeparationResult(
                all_vocals_path=all_vocals_path,
                instrumental_path=instrumental_path,
                lead_vocals_path=lead_vocals_path,
                backing_vocals_path=None,
            )

        # Stage 2: Lead Vocals vs. Backing Vocals / Harmonies
        if not (
            lead_vocals_path.exists()
            and lead_vocals_path.stat().st_size > 0
            and backing_vocals_path.exists()
            and backing_vocals_path.stat().st_size > 0
        ):
            stage2_dir = chunk_dir / "_stage2"
            if stage2_dir.exists():
                shutil.rmtree(stage2_dir)
            outputs2 = self.backend.separate_file(
                all_vocals_path,
                stage2_dir,
                model_filename=self.karaoke_model,
                cache_dir=self.cache_dir,
                log_path=log_path,
            )
            lead_stem, backing_stems = _classify_two_stems(outputs2)
            shutil.move(str(lead_stem), str(lead_vocals_path))
            _merge_stems_to_wav(
                backing_stems, backing_vocals_path, log_path=log_path, runner=self.runner
            )
            shutil.rmtree(stage2_dir, ignore_errors=True)

        return SeparationResult(
            all_vocals_path=all_vocals_path,
            instrumental_path=instrumental_path,
            lead_vocals_path=lead_vocals_path,
            backing_vocals_path=backing_vocals_path,
        )
