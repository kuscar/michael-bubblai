"""Tests for configuration, path safety, and Colab/local storage resolution."""

from pathlib import Path

import pytest

from michael_bubblai.config import (
    AppSettings,
    StoragePaths,
    resolve_storage_root,
    resolve_within_root,
    sanitize_filename,
    sanitize_id,
)


def test_sanitize_id_accepts_valid_slugs() -> None:
    assert sanitize_id("  My-Voice_01 ") == "my-voice_01"
    assert sanitize_id("christmas 2026") == "christmas-2026"


@pytest.mark.parametrize("bad_id", ["", "../escape", "a/b", ".hidden", "voice.name"])
def test_sanitize_id_rejects_traversal_and_invalid_chars(bad_id: str) -> None:
    with pytest.raises(ValueError):
        sanitize_id(bad_id)


def test_sanitize_filename_strips_directories() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("my song (take 1).wav") == "my_song__take_1_.wav"


def test_resolve_within_root_blocks_escape(tmp_path: Path) -> None:
    inside = resolve_within_root(tmp_path, "voices", "demo")
    assert inside == (tmp_path / "voices" / "demo").resolve()

    with pytest.raises(ValueError):
        resolve_within_root(tmp_path, "..", "outside")


def test_resolve_storage_root_local_and_colab_drive_fallback(tmp_path: Path) -> None:
    local_dir = tmp_path / "local_data"
    drive_mount = tmp_path / "drive" / "MyDrive"
    drive_project = drive_mount / "michael-bubblai"

    # Non-Colab defaults to local_dir even if drive path exists
    drive_mount.mkdir(parents=True)
    resolved_local = resolve_storage_root(
        local_root=local_dir,
        colab_drive_root=drive_project,
        drive_mount_marker=drive_mount,
        force_colab=False,
    )
    assert resolved_local == local_dir.resolve()

    # Colab with mounted Drive uses Drive directory
    resolved_colab_drive = resolve_storage_root(
        local_root=local_dir,
        colab_drive_root=drive_project,
        drive_mount_marker=drive_mount,
        force_colab=True,
    )
    assert resolved_colab_drive == drive_project

    # Colab without mounted Drive falls back to local_dir
    resolved_colab_fallback = resolve_storage_root(
        local_root=local_dir,
        colab_drive_root=drive_project,
        drive_mount_marker=tmp_path / "missing_drive",
        force_colab=True,
    )
    assert resolved_colab_fallback == local_dir.resolve()


def test_storage_paths_and_settings(tmp_path: Path) -> None:
    settings = AppSettings(storage_root=tmp_path)
    paths = settings.get_storage_paths()
    assert isinstance(paths, StoragePaths)
    paths.ensure_base_dirs()

    assert paths.voices_root.is_dir()
    assert paths.jobs_root.is_dir()
    assert paths.cache_root.is_dir()
    assert paths.voice_raw_dir("my_voice") == (tmp_path / "voices" / "my_voice" / "raw").resolve()
    assert paths.job_output_dir("job-1") == (tmp_path / "jobs" / "job-1" / "output").resolve()
