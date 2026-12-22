"""Integration tests for voice training and resumable long-form cover pipelines."""

import json
import subprocess
from pathlib import Path

import pytest

from michael_bubblai.config import AppSettings, StoragePaths
from michael_bubblai.face_engine import FaceSwapConfig, FaceSwapper, FaceValidationResult
from michael_bubblai.pipeline import (
    apply_face_swap_to_job,
    derive_job_id,
    generate_youtube_cover,
    prepare_face_profile,
    prepare_voice_clips,
    train_voice_model,
)
from michael_bubblai.rvc_engine import VoiceConverter, VoiceTrainer
from michael_bubblai.separator import StemSeparator
from michael_bubblai.state import FaceStatus, JobStage, StateStore, VoiceStatus
from michael_bubblai.youtube import YouTubeDownloadResult


def _make_fake_runner(duration_seconds: float = 650.0) -> object:
    probe_payload = json.dumps(
        {
            "format": {"duration": str(duration_seconds)},
            "streams": [
                {"codec_type": "video"},
                {"codec_type": "audio", "sample_rate": "44100", "channels": 2},
            ],
        }
    )

    def runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout=probe_payload, stderr="")
        if cmd[0] == "ffmpeg":
            Path(cmd[-1]).parent.mkdir(parents=True, exist_ok=True)
            Path(cmd[-1]).write_bytes(b"ffmpeg-output")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    return runner


class _FakeSepBackend:
    def __init__(self) -> None:
        self.calls = 0

    def separate_file(
        self,
        input_audio: Path,
        output_dir: Path,
        *,
        model_filename: str,
        cache_dir: Path,
        log_path: Path | None = None,
    ) -> list[Path]:
        self.calls += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        vocals = output_dir / f"{input_audio.stem}_(Vocals).wav"
        inst = output_dir / f"{input_audio.stem}_(Instrumental).wav"
        vocals.write_bytes(b"vocals")
        inst.write_bytes(b"inst")
        return [vocals, inst]


class _FlakyApplioBackend:
    def __init__(self, applio_dir: Path, *, fail_on_infer_call: int | None = None) -> None:
        self._applio_dir = applio_dir
        self.fail_on_infer_call = fail_on_infer_call
        self.infer_calls = 0

    @property
    def applio_dir(self) -> Path:
        return self._applio_dir

    def run_core(self, subcommand: str, args: list[str], *, log_path: Path | None = None) -> None:
        if subcommand == "train":
            name = args[args.index("--model-name") + 1]
            logs_dir = self._applio_dir / "logs" / name
            logs_dir.mkdir(parents=True, exist_ok=True)
            (logs_dir / f"{name}.pth").write_bytes(b"pth")
        elif subcommand == "index":
            name = args[args.index("--model-name") + 1]
            logs_dir = self._applio_dir / "logs" / name
            logs_dir.mkdir(parents=True, exist_ok=True)
            (logs_dir / f"added_{name}.index").write_bytes(b"idx")
        elif subcommand == "infer":
            self.infer_calls += 1
            if self.fail_on_infer_call == self.infer_calls:
                raise RuntimeError("Simulated Colab disconnect")
            out_path = Path(args[args.index("--output-path") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"cloned")


def test_end_to_end_training_and_resumable_cover_pipeline(tmp_path: Path) -> None:
    settings = AppSettings(
        storage_root=tmp_path, chunk_duration_seconds=300, chunk_overlap_seconds=2
    )
    store = StateStore(StoragePaths(tmp_path))
    runner = _make_fake_runner(duration_seconds=650.0)

    clip1 = tmp_path / "take1.mp3"
    clip1.write_bytes(b"mp3")
    profile = prepare_voice_clips(
        "my_voice",
        "My Voice",
        [clip1],
        store=store,
        settings=settings,
        runner=runner,  # type: ignore[arg-type]
    )
    assert profile.status == VoiceStatus.CLIPS_READY

    flaky_applio = _FlakyApplioBackend(tmp_path / "applio", fail_on_infer_call=2)
    trainer = VoiceTrainer(flaky_applio)
    trained = train_voice_model("my_voice", store=store, settings=settings, trainer=trainer)
    assert trained.status == VoiceStatus.READY

    sep_backend = _FakeSepBackend()
    separator = StemSeparator(
        cache_dir=store.paths.cache_root,
        backend=sep_backend,
        runner=runner,  # type: ignore[arg-type]
    )
    converter = VoiceConverter(flaky_applio)

    download_calls = 0

    def fake_download(
        url: str, out_dir: Path, *, log_path: Path | None = None
    ) -> YouTubeDownloadResult:
        nonlocal download_calls
        download_calls += 1
        out_dir.mkdir(parents=True, exist_ok=True)
        mp4 = out_dir / "source.mp4"
        mp4.write_bytes(b"mp4")
        return YouTubeDownloadResult(
            url=url,
            video_id="buble",
            title="Christmas Fireplace",
            duration_seconds=650.0,
            media_path=mp4,
        )

    url = "https://www.youtube.com/watch?v=buble123"
    # First run fails on chunk 2 (2nd infer call)
    with pytest.raises(RuntimeError, match="Simulated Colab disconnect"):
        generate_youtube_cover(
            url,
            "my_voice",
            store=store,
            settings=settings,
            downloader=fake_download,
            separator=separator,
            converter=converter,
            runner=runner,  # type: ignore[arg-type]
        )

    job_id = derive_job_id(url, "my_voice")
    failed_state = store.load_job(job_id)
    assert failed_state.stage == JobStage.FAILED
    assert failed_state.chunks[0].converted_done is True
    assert failed_state.chunks[1].converted_done is False

    # Second run resumes cleanly: skips download, split, chunk 0, and separation of chunk 1
    flaky_applio.fail_on_infer_call = None
    finished = generate_youtube_cover(
        url,
        "my_voice",
        store=store,
        settings=settings,
        downloader=fake_download,
        separator=separator,
        converter=converter,
        runner=runner,  # type: ignore[arg-type]
    )
    assert finished.stage == JobStage.COMPLETED
    assert finished.final_output_path is not None
    assert Path(finished.final_output_path).exists()
    assert download_calls == 1
    # 3 chunks * 2 stages = 6 total separation backend calls across both runs (no duplicate work)
    assert sep_backend.calls == 6


def test_auto_voice_selection_and_cache_invalidation_on_setting_change(tmp_path: Path) -> None:
    settings = AppSettings(
        storage_root=tmp_path, chunk_duration_seconds=300, chunk_overlap_seconds=2
    )
    store = StateStore(StoragePaths(tmp_path))
    runner = _make_fake_runner(duration_seconds=120.0)

    clip1 = tmp_path / "clip.mp3"
    clip1.write_bytes(b"mp3")
    prepare_voice_clips(
        "only_voice",
        "Only Voice",
        [clip1],
        store=store,
        settings=settings,
        runner=runner,  # type: ignore[arg-type]
    )
    applio = _FlakyApplioBackend(tmp_path / "applio")
    train_voice_model("only_voice", store=store, settings=settings, trainer=VoiceTrainer(applio))

    sep_backend = _FakeSepBackend()
    separator = StemSeparator(
        cache_dir=store.paths.cache_root,
        backend=sep_backend,
        runner=runner,  # type: ignore[arg-type]
    )
    converter = VoiceConverter(applio)

    def fake_download(
        url: str, out_dir: Path, *, max_height: int = 1080, log_path: Path | None = None
    ) -> YouTubeDownloadResult:
        assert max_height == 1080
        out_dir.mkdir(parents=True, exist_ok=True)
        mp4 = out_dir / "source.mp4"
        mp4.write_bytes(b"mp4")
        return YouTubeDownloadResult(
            url=url, video_id="song1", title="Test Song", duration_seconds=120.0, media_path=mp4
        )

    url = "https://www.youtube.com/watch?v=song1"
    job1 = generate_youtube_cover(
        url,
        "auto",
        store=store,
        settings=settings,
        auto_tune=True,
        downloader=fake_download,
        separator=separator,
        converter=converter,
        runner=runner,  # type: ignore[arg-type]
    )
    assert job1.voice_id == "only_voice"
    assert job1.auto_tune is True
    assert job1.auto_tune_summary is not None
    assert applio.infer_calls == 1

    # Re-running with manual RVC changes invalidates conversion without re-separating
    job2 = generate_youtube_cover(
        url,
        "only_voice",
        store=store,
        settings=settings,
        auto_tune=False,
        index_rate=0.75,
        rms_mix_rate=0.30,
        downloader=fake_download,
        separator=separator,
        converter=converter,
        runner=runner,  # type: ignore[arg-type]
    )
    assert job2.auto_tune is False
    assert job2.index_rate == 0.75
    assert applio.infer_calls == 2
    assert sep_backend.calls == 2  # separation cached & reused!


class _FakeFaceBackend:
    def __init__(self, ff_dir: Path, *, reject_substr: str | None = None) -> None:
        self._ff_dir = ff_dir
        self.reject_substr = reject_substr
        self.swap_calls = 0
        self.last_args: list[str] = []

    @property
    def facefusion_dir(self) -> Path:
        return self._ff_dir

    def run_headless(self, args: list[str], *, log_path: Path | None = None) -> None:
        self.swap_calls += 1
        self.last_args = list(args)
        out_path = Path(args[args.index("--output-path") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"swapped-video")

    def validate_photos(
        self, photo_paths: list[Path], *, log_path: Path | None = None
    ) -> FaceValidationResult:
        valid = []
        rejected = []
        for p in photo_paths:
            if self.reject_substr and self.reject_substr in p.name:
                rejected.append(p)
            else:
                valid.append(p)
        return FaceValidationResult(valid_photos=valid, rejected_photos=rejected)


def test_face_profile_parallel_swap_and_posthoc_apply(tmp_path: Path) -> None:
    settings = AppSettings(
        storage_root=tmp_path, chunk_duration_seconds=300, chunk_overlap_seconds=2
    )
    store = StateStore(StoragePaths(tmp_path))
    mux_video_inputs: list[str] = []
    base_runner = _make_fake_runner(duration_seconds=120.0)

    def tracking_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "ffmpeg" and "-movflags" in cmd:
            mux_video_inputs.append(cmd[cmd.index("-i") + 1])
        return base_runner(cmd, **kwargs)  # type: ignore[operator]

    # Prepare voice + trained model
    clip = tmp_path / "voice.wav"
    clip.write_bytes(b"wav")
    prepare_voice_clips("v1", "V1", [clip], store=store, settings=settings, runner=tracking_runner)
    applio = _FlakyApplioBackend(tmp_path / "applio")
    train_voice_model("v1", store=store, settings=settings, trainer=VoiceTrainer(applio))

    # Prepare face profile (one valid photo, one rejected photo)
    good_img = tmp_path / "good.jpg"
    bad_img = tmp_path / "blurry_bad.jpg"
    good_img.write_bytes(b"jpg1")
    bad_img.write_bytes(b"jpg2")
    face_backend = _FakeFaceBackend(tmp_path / "facefusion", reject_substr="bad")
    swapper = FaceSwapper(face_backend)
    face_profile = prepare_face_profile(
        "user_face",
        "User Face",
        [good_img, bad_img],
        store=store,
        settings=settings,
        face_swapper=swapper,
        runner=tracking_runner,
    )
    assert face_profile.status == FaceStatus.READY
    assert face_profile.valid_face_count == 1
    assert len(face_profile.rejected_files) == 1

    sep_backend = _FakeSepBackend()
    separator = StemSeparator(
        cache_dir=store.paths.cache_root,
        backend=sep_backend,
        runner=tracking_runner,
    )
    converter = VoiceConverter(applio)

    def fake_download(
        url: str, out_dir: Path, *, max_height: int = 1080, log_path: Path | None = None
    ) -> YouTubeDownloadResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        mp4 = out_dir / "source.mp4"
        mp4.write_bytes(b"mp4")
        return YouTubeDownloadResult(
            url=url, video_id="abc", title="Song", duration_seconds=120.0, media_path=mp4
        )

    # 1) Run audio-only cover first -> muxes original video_only.mp4
    url = "https://www.youtube.com/watch?v=abc12345678"
    audio_job = generate_youtube_cover(
        url,
        "v1",
        store=store,
        settings=settings,
        downloader=fake_download,
        separator=separator,
        converter=converter,
        runner=tracking_runner,
    )
    assert audio_job.stage == JobStage.COMPLETED
    assert audio_job.face_swap_done is False
    assert mux_video_inputs[-1].endswith("video_only.mp4")
    sep_calls_after_audio = sep_backend.calls

    # 2) Apply face swap post-hoc -> skips audio, runs face swap once, remuxes swapped_video.mp4
    face_cfg = FaceSwapConfig(
        execution_providers=["cpu"],
        execution_device_id="0",
        output_video_encoder="libx264",
    )
    swapped_job = apply_face_swap_to_job(
        audio_job.job_id,
        "user_face",
        store=store,
        settings=settings,
        face_swap_config=face_cfg,
        face_swapper=swapper,
        runner=tracking_runner,
    )
    assert swapped_job.stage == JobStage.COMPLETED
    assert swapped_job.face_swap_done is True
    assert sep_backend.calls == sep_calls_after_audio
    assert face_backend.swap_calls == 1
    assert mux_video_inputs[-1].endswith("swapped_video.mp4")

    # 3) Fresh run with face_id + parallel_audio_video=True runs both branches and muxes swapped
    url2 = "https://www.youtube.com/watch?v=xyz98765432"
    both_job = generate_youtube_cover(
        url2,
        "v1",
        store=store,
        settings=settings,
        face_id="user_face",
        face_swap_config=face_cfg,
        parallel_audio_video=True,
        downloader=fake_download,
        separator=separator,
        converter=converter,
        face_swapper=swapper,
        runner=tracking_runner,
    )
    assert both_job.stage == JobStage.COMPLETED
    assert both_job.face_swap_done is True
    assert face_backend.swap_calls == 2
    assert mux_video_inputs[-1].endswith("swapped_video.mp4")
