"""Persistent state models and atomic JSON store for voices and resumable cover jobs."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from michael_bubblai.config import StoragePaths, sanitize_id


def _utc_now() -> datetime:
    return datetime.now(UTC)


class VoiceStatus(StrEnum):
    """Lifecycle status for a voice profile."""

    CREATED = "created"
    CLIPS_READY = "clips_ready"
    TRAINING = "training"
    READY = "ready"
    FAILED = "failed"


class VoiceProfile(BaseModel):
    """Metadata for a user voice profile and its trained RVC v2 artifacts."""

    voice_id: str
    display_name: str
    status: VoiceStatus = VoiceStatus.CREATED
    sample_rate: int = 40000
    clip_files: list[str] = Field(default_factory=list)
    total_duration_seconds: float = 0.0
    model_pth: str | None = None
    model_index: str | None = None
    epochs_trained: int = 0
    median_f0_hz: float | None = None
    p10_f0_hz: float | None = None
    p90_f0_hz: float | None = None
    active_rms_db: float | None = None
    low_mid_rel_db: float | None = None
    presence_rel_db: float | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)


class JobStage(StrEnum):
    """Pipeline stage for a YouTube cover job."""

    PENDING = "pending"
    DOWNLOADING = "downloading"
    SPLITTING = "splitting"
    CHUNKING = "chunking"
    SEPARATING = "separating"
    CONVERTING = "converting"
    MIXING = "mixing"
    MUXING = "muxing"
    COMPLETED = "completed"
    FAILED = "failed"


class ChunkCheckpoint(BaseModel):
    """Per-chunk artifact paths and completion flags for resumable long-form runs."""

    index: int
    start_seconds: float
    end_seconds: float
    raw_chunk_path: str
    all_vocals_path: str | None = None
    instrumental_path: str | None = None
    lead_vocals_path: str | None = None
    backing_vocals_path: str | None = None
    cloned_lead_path: str | None = None
    mixed_chunk_path: str | None = None
    separated_done: bool = False
    converted_done: bool = False
    mixed_done: bool = False


class CoverJobState(BaseModel):
    """Resumable state for a YouTube cover generation job."""

    job_id: str
    youtube_url: str
    voice_id: str
    stage: JobStage = JobStage.PENDING
    pitch_shift: int = 0
    vocal_gain_db: float = 0.0
    instrumental_gain_db: float = 0.0
    backing_gain_db: float = 0.0
    index_rate: float = 0.90
    rms_mix_rate: float = 0.45
    protect: float = 0.12
    f0_method: str = "rmvpe"
    auto_tune: bool = True
    auto_tune_summary: str | None = None
    vocal_presence_enhance: bool = True
    isolate_lead_vocals: bool = True
    source_media_path: str | None = None
    video_only_path: str | None = None
    audio_wav_path: str | None = None
    chunks: list[ChunkCheckpoint] = Field(default_factory=list)
    final_audio_path: str | None = None
    final_output_path: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(f"{target.suffix}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, target)


class StateStore:
    """Atomic JSON store for voice profiles and cover jobs inside `StoragePaths`."""

    def __init__(self, paths: StoragePaths) -> None:
        self.paths = paths
        self.paths.ensure_base_dirs()

    def save_voice(self, profile: VoiceProfile) -> VoiceProfile:
        profile.voice_id = sanitize_id(profile.voice_id)
        profile.updated_at = _utc_now()
        target = self.paths.voice_profile_path(profile.voice_id)
        _atomic_write_text(target, profile.model_dump_json(indent=2))
        return profile

    def load_voice(self, voice_id: str) -> VoiceProfile:
        target = self.paths.voice_profile_path(voice_id)
        if not target.exists():
            raise FileNotFoundError(f"Voice profile not found: {voice_id}")
        return VoiceProfile.model_validate_json(target.read_text(encoding="utf-8"))

    def list_voices(self) -> list[VoiceProfile]:
        profiles: list[VoiceProfile] = []
        if not self.paths.voices_root.exists():
            return profiles
        for entry in sorted(self.paths.voices_root.iterdir()):
            profile_file = entry / "profile.json"
            if entry.is_dir() and profile_file.exists():
                profiles.append(
                    VoiceProfile.model_validate_json(profile_file.read_text(encoding="utf-8"))
                )
        return profiles

    def save_job(self, job: CoverJobState) -> CoverJobState:
        job.job_id = sanitize_id(job.job_id)
        job.voice_id = sanitize_id(job.voice_id)
        job.updated_at = _utc_now()
        target = self.paths.job_state_path(job.job_id)
        _atomic_write_text(target, job.model_dump_json(indent=2))
        return job

    def load_job(self, job_id: str) -> CoverJobState:
        target = self.paths.job_state_path(job_id)
        if not target.exists():
            raise FileNotFoundError(f"Job not found: {job_id}")
        return CoverJobState.model_validate_json(target.read_text(encoding="utf-8"))

    def list_jobs(self) -> list[CoverJobState]:
        jobs: list[CoverJobState] = []
        if not self.paths.jobs_root.exists():
            return jobs
        for entry in sorted(self.paths.jobs_root.iterdir()):
            job_file = entry / "job.json"
            if entry.is_dir() and job_file.exists():
                jobs.append(CoverJobState.model_validate_json(job_file.read_text(encoding="utf-8")))
        return jobs
