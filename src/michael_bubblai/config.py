"""Configuration, path safety, and Colab/local storage resolution."""

from __future__ import annotations

import os
import re
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def is_colab_environment() -> bool:
    """Return True when executing inside a Google Colab runtime."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    try:
        import google.colab  # type: ignore[import-not-found]  # noqa: F401

        return True
    except ImportError:
        return False


def sanitize_id(raw: str) -> str:
    """Validate and normalize an identifier (voice_id or job_id) to prevent path traversal."""
    cleaned = raw.strip().lower().replace(" ", "-")
    if not _ID_PATTERN.fullmatch(cleaned):
        raise ValueError(
            f"Invalid identifier {raw!r}: must match ^[a-zA-Z0-9][a-zA-Z0-9_-]{{0,63}}$"
        )
    return cleaned


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from a user-supplied filename."""
    name = Path(filename).name
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", name).strip("._")
    if not cleaned:
        raise ValueError(f"Invalid filename: {filename!r}")
    return cleaned


def resolve_within_root(root: Path, *parts: str) -> Path:
    """Resolve a path under `root` and raise ValueError if it escapes `root`."""
    resolved_root = root.resolve()
    candidate = resolved_root.joinpath(*parts).resolve()
    if not candidate.is_relative_to(resolved_root):
        raise ValueError(f"Path escapes storage root: {candidate}")
    return candidate


def resolve_storage_root(
    preferred_root: Path | None = None,
    *,
    local_root: Path = Path("data"),
    colab_drive_root: Path = Path("/content/drive/MyDrive/michael-bubblai"),
    drive_mount_marker: Path = Path("/content/drive/MyDrive"),
    force_colab: bool | None = None,
) -> Path:
    """Resolve runtime storage: explicit path, Drive on Colab when mounted, else local `data/`."""
    if preferred_root is not None:
        return preferred_root.expanduser().resolve()

    in_colab = is_colab_environment() if force_colab is None else force_colab
    if in_colab and drive_mount_marker.exists() and os.access(drive_mount_marker, os.W_OK):
        return colab_drive_root

    return local_root.expanduser().resolve()


class StoragePaths:
    """Safe path accessor rooted inside the active storage directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()

    @property
    def voices_root(self) -> Path:
        return resolve_within_root(self.root, "voices")

    @property
    def faces_root(self) -> Path:
        return resolve_within_root(self.root, "faces")

    @property
    def jobs_root(self) -> Path:
        return resolve_within_root(self.root, "jobs")

    @property
    def cache_root(self) -> Path:
        return resolve_within_root(self.root, "cache")

    def ensure_base_dirs(self) -> None:
        self.voices_root.mkdir(parents=True, exist_ok=True)
        self.faces_root.mkdir(parents=True, exist_ok=True)
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def voice_dir(self, voice_id: str) -> Path:
        safe_id = sanitize_id(voice_id)
        return resolve_within_root(self.voices_root, safe_id)

    def voice_raw_dir(self, voice_id: str) -> Path:
        return resolve_within_root(self.voice_dir(voice_id), "raw")

    def voice_model_dir(self, voice_id: str) -> Path:
        return resolve_within_root(self.voice_dir(voice_id), "model")

    def voice_profile_path(self, voice_id: str) -> Path:
        return resolve_within_root(self.voice_dir(voice_id), "profile.json")

    def face_dir(self, face_id: str) -> Path:
        safe_id = sanitize_id(face_id)
        return resolve_within_root(self.faces_root, safe_id)

    def face_raw_dir(self, face_id: str) -> Path:
        return resolve_within_root(self.face_dir(face_id), "raw")

    def face_profile_path(self, face_id: str) -> Path:
        return resolve_within_root(self.face_dir(face_id), "profile.json")

    def job_dir(self, job_id: str) -> Path:
        safe_id = sanitize_id(job_id)
        return resolve_within_root(self.jobs_root, safe_id)

    def job_source_dir(self, job_id: str) -> Path:
        return resolve_within_root(self.job_dir(job_id), "source")

    def job_chunks_dir(self, job_id: str) -> Path:
        return resolve_within_root(self.job_dir(job_id), "chunks")

    def job_face_dir(self, job_id: str) -> Path:
        return resolve_within_root(self.job_dir(job_id), "face")

    def job_output_dir(self, job_id: str) -> Path:
        return resolve_within_root(self.job_dir(job_id), "output")

    def job_state_path(self, job_id: str) -> Path:
        return resolve_within_root(self.job_dir(job_id), "job.json")

    def job_log_path(self, job_id: str) -> Path:
        return resolve_within_root(self.job_dir(job_id), "job.log")


class AppSettings(BaseSettings):
    """Application settings with sensible defaults for local uv and Colab GPUs."""

    model_config = SettingsConfigDict(env_prefix="BUBBLAI_", extra="ignore")

    storage_root: Path | None = Field(default=None)
    local_data_dir: Path = Field(default=Path("data"))
    colab_drive_dir: Path = Field(default=Path("/content/drive/MyDrive/michael-bubblai"))

    # Video download defaults (cap at 1080p H.264 for universal playback & speed)
    max_video_height: int = Field(default=1080, ge=360, le=2160)

    # Audio & chunking defaults (sized for 1-hour compilations on 15GB T4 GPUs)
    target_audio_sample_rate: int = Field(default=44100, ge=16000, le=96000)
    chunk_duration_seconds: int = Field(default=300, ge=30, le=1800)
    chunk_overlap_seconds: float = Field(default=2.0, ge=0.0, le=15.0)

    # Separation defaults (2-stage: vocal/instrumental + lead/backing karaoke)
    separation_model: str = Field(default="model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    fallback_separation_model: str = Field(default="htdemucs_ft.yaml")
    karaoke_model: str = Field(default="mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt")

    # RVC v2 / Applio defaults
    rvc_sample_rate: int = Field(default=40000)
    rvc_f0_method: str = Field(default="rmvpe")
    rvc_embedder_model: str = Field(default="contentvec")
    rvc_default_epochs: int = Field(default=250, ge=1, le=2000)
    rvc_default_batch_size: int = Field(default=8, ge=1, le=64)
    rvc_default_pitch: int = Field(default=0, ge=-24, le=24)
    rvc_default_index_rate: float = Field(default=0.90, ge=0.0, le=1.0)
    rvc_default_rms_mix_rate: float = Field(default=0.45, ge=0.0, le=1.0)
    rvc_default_protect: float = Field(default=0.12, ge=0.0, le=0.5)
    auto_tune_enabled: bool = Field(default=True)
    vocal_presence_enhance: bool = Field(default=True)

    # FaceFusion face-swapping defaults (high quality + fast GPU execution)
    face_swapper_model: str = Field(default="hyperswap_1a_256")
    face_swapper_pixel_boost: str = Field(default="512x512")
    face_swapper_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    face_enhancer_enabled: bool = Field(default=True)
    face_enhancer_model: str = Field(default="gfpgan_1.4")
    face_enhancer_blend: int = Field(default=80, ge=0, le=100)
    face_selector_mode: str = Field(default="many")
    face_occluder_model: str = Field(default="xseg_2")
    face_mask_types: list[str] = Field(default_factory=lambda: ["box", "occlusion"])
    face_execution_thread_count: int = Field(default=16, ge=1, le=32)
    face_video_memory_strategy: str = Field(default="tolerant")
    face_output_video_preset: str = Field(default="fast")
    face_output_video_quality: int = Field(default=85, ge=0, le=100)

    def get_storage_paths(self) -> StoragePaths:
        root = resolve_storage_root(
            self.storage_root,
            local_root=self.local_data_dir,
            colab_drive_root=self.colab_drive_dir,
        )
        return StoragePaths(root)
