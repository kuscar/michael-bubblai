"""Tests for voice profile and resumable cover job state persistence."""

from pathlib import Path

import pytest

from michael_bubblai.config import StoragePaths
from michael_bubblai.state import (
    ChunkCheckpoint,
    CoverJobState,
    FaceProfile,
    FaceStatus,
    JobStage,
    StateStore,
    VoiceProfile,
    VoiceStatus,
)


def test_voice_profile_roundtrip_and_list(tmp_path: Path) -> None:
    store = StateStore(StoragePaths(tmp_path))
    profile = VoiceProfile(
        voice_id="crooner",
        display_name="My Crooner Voice",
        status=VoiceStatus.READY,
        clip_files=["clip1.wav", "clip2.wav"],
        total_duration_seconds=420.5,
        model_pth="/tmp/crooner.pth",
        model_index="/tmp/crooner.index",
    )
    store.save_voice(profile)

    loaded = store.load_voice("crooner")
    assert loaded.display_name == "My Crooner Voice"
    assert loaded.status == VoiceStatus.READY
    assert loaded.total_duration_seconds == 420.5
    assert [v.voice_id for v in store.list_voices()] == ["crooner"]


def test_cover_job_checkpoint_persistence(tmp_path: Path) -> None:
    store = StateStore(StoragePaths(tmp_path))
    job = CoverJobState(
        job_id="buble-fireplace",
        youtube_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        voice_id="crooner",
        stage=JobStage.SEPARATING,
        chunks=[
            ChunkCheckpoint(
                index=0,
                start_seconds=0.0,
                end_seconds=302.0,
                raw_chunk_path="chunks/0000.wav",
                lead_vocals_path="chunks/0000_lead.wav",
                separated_done=True,
            ),
            ChunkCheckpoint(
                index=1,
                start_seconds=300.0,
                end_seconds=602.0,
                raw_chunk_path="chunks/0001.wav",
                separated_done=False,
            ),
        ],
    )
    store.save_job(job)

    loaded = store.load_job("buble-fireplace")
    assert loaded.stage == JobStage.SEPARATING
    assert len(loaded.chunks) == 2
    assert loaded.chunks[0].separated_done is True
    assert loaded.chunks[1].separated_done is False
    assert [j.job_id for j in store.list_jobs()] == ["buble-fireplace"]


def test_face_profile_roundtrip_and_list(tmp_path: Path) -> None:
    store = StateStore(StoragePaths(tmp_path))
    profile = FaceProfile(
        face_id="my_face",
        display_name="My Face",
        status=FaceStatus.READY,
        photo_files=["000_front.png", "001_side.png"],
        rejected_files=["002_blur.png"],
        valid_face_count=2,
    )
    store.save_face(profile)

    loaded = store.load_face("my_face")
    assert loaded.display_name == "My Face"
    assert loaded.status == FaceStatus.READY
    assert loaded.valid_face_count == 2
    assert [f.face_id for f in store.list_faces()] == ["my_face"]


def test_missing_voice_or_job_raises(tmp_path: Path) -> None:
    store = StateStore(StoragePaths(tmp_path))
    with pytest.raises(FileNotFoundError):
        store.load_voice("nonexistent")
    with pytest.raises(FileNotFoundError):
        store.load_face("nonexistent")
    with pytest.raises(FileNotFoundError):
        store.load_job("nonexistent")
