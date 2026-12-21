"""End-to-end orchestration for voice training and resumable long-form cover jobs."""

from __future__ import annotations

import hashlib
import inspect
import shutil
from collections.abc import Callable
from pathlib import Path

from michael_bubblai.autotune import (
    analyze_voice_profile_clips,
    analyze_wav_metrics,
    ensure_voice_acoustic_profile,
    list_ready_voice_profiles,
    plan_song_autotune,
    select_best_voice_profile,
)
from michael_bubblai.config import AppSettings, sanitize_filename, sanitize_id
from michael_bubblai.media import (
    CommandRunner,
    chunk_audio,
    mix_stems,
    mux_video_and_audio,
    prepare_voice_clip,
    run_media_command,
    split_video_and_audio,
    stitch_audio_chunks,
)
from michael_bubblai.rvc_engine import (
    RvcInferenceConfig,
    RvcTrainingConfig,
    SubprocessApplioBackend,
    VoiceConverter,
    VoiceTrainer,
)
from michael_bubblai.separator import StemSeparator
from michael_bubblai.state import (
    ChunkCheckpoint,
    CoverJobState,
    JobStage,
    StateStore,
    VoiceProfile,
    VoiceStatus,
)
from michael_bubblai.youtube import (
    YouTubeDownloadResult,
    download_youtube_video,
    validate_youtube_url,
)

ProgressCallback = Callable[[str, int, int, str], None]
DownloaderFn = Callable[..., YouTubeDownloadResult]


def derive_job_id(youtube_url: str, voice_id: str) -> str:
    """Derive a deterministic, path-safe job ID so re-runs resume automatically."""
    normalized_url = validate_youtube_url(youtube_url)
    safe_voice = sanitize_id(voice_id)
    digest = hashlib.sha256(f"{safe_voice}:{normalized_url}".encode()).hexdigest()[:10]
    prefix = safe_voice[:40]
    return f"{prefix}-{digest}"


def _notify(
    callback: ProgressCallback | None,
    stage: str,
    current: int,
    total: int,
    message: str,
) -> None:
    if callback is not None:
        callback(stage, current, total, message)


def _unlink_if_exists(path_str: str | None) -> None:
    if not path_str:
        return
    p = Path(path_str)
    if p.exists():
        p.unlink()


def _invalidate_final_outputs(job: CoverJobState) -> None:
    _unlink_if_exists(job.final_audio_path)
    _unlink_if_exists(job.final_output_path)
    job.final_audio_path = None
    job.final_output_path = None


def _invalidate_mixing(job: CoverJobState) -> None:
    for chunk in job.chunks:
        _unlink_if_exists(chunk.mixed_chunk_path)
        chunk.mixed_chunk_path = None
        chunk.mixed_done = False
    _invalidate_final_outputs(job)


def _invalidate_conversion(job: CoverJobState) -> None:
    for chunk in job.chunks:
        _unlink_if_exists(chunk.cloned_lead_path)
        chunk.cloned_lead_path = None
        chunk.converted_done = False
    _invalidate_mixing(job)


def _invalidate_separation(job: CoverJobState) -> None:
    for chunk in job.chunks:
        _unlink_if_exists(chunk.lead_vocals_path)
        _unlink_if_exists(chunk.backing_vocals_path)
        chunk.lead_vocals_path = None
        chunk.backing_vocals_path = None
        chunk.separated_done = False
    _invalidate_conversion(job)


def prepare_voice_clips(
    voice_id: str,
    display_name: str,
    clip_paths: list[Path],
    *,
    store: StateStore,
    settings: AppSettings,
    runner: CommandRunner = run_media_command,
) -> VoiceProfile:
    """Validate and convert input voice clips into normalized WAV files for RVC training."""
    if not clip_paths:
        raise ValueError("Provide at least one audio clip to prepare a voice profile.")

    safe_id = sanitize_id(voice_id)
    raw_dir = store.paths.voice_raw_dir(safe_id)
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_path = store.paths.voice_dir(safe_id) / "prepare.log"

    prepared_names: list[str] = []
    total_duration = 0.0
    for idx, src in enumerate(clip_paths):
        if not src.exists():
            raise FileNotFoundError(f"Voice clip not found: {src}")
        dest_name = f"{idx:03d}_{sanitize_filename(src.stem)}.wav"
        dest_path = raw_dir / dest_name
        duration = prepare_voice_clip(
            src,
            dest_path,
            sample_rate=settings.rvc_sample_rate,
            log_path=log_path,
            runner=runner,
        )
        prepared_names.append(dest_name)
        total_duration += duration

    acoustics = analyze_voice_profile_clips(raw_dir)
    profile = VoiceProfile(
        voice_id=safe_id,
        display_name=display_name.strip() or safe_id,
        status=VoiceStatus.CLIPS_READY,
        sample_rate=settings.rvc_sample_rate,
        clip_files=prepared_names,
        total_duration_seconds=round(total_duration, 3),
        median_f0_hz=acoustics.median_f0_hz if acoustics else None,
        p10_f0_hz=acoustics.p10_f0_hz if acoustics else None,
        p90_f0_hz=acoustics.p90_f0_hz if acoustics else None,
        active_rms_db=acoustics.active_rms_db if acoustics else None,
        low_mid_rel_db=acoustics.low_mid_rel_db if acoustics else None,
        presence_rel_db=acoustics.presence_rel_db if acoustics else None,
    )
    return store.save_voice(profile)


def train_voice_model(
    voice_id: str,
    *,
    store: StateStore,
    settings: AppSettings,
    training_config: RvcTrainingConfig | None = None,
    trainer: VoiceTrainer | None = None,
    applio_dir: Path | None = None,
    show_progress: bool = False,
) -> VoiceProfile:
    """Train an RVC v2 voice model and FAISS index for an existing voice profile."""
    safe_id = sanitize_id(voice_id)
    profile = store.load_voice(safe_id)
    raw_dir = store.paths.voice_raw_dir(safe_id)
    model_dir = store.paths.voice_model_dir(safe_id)
    log_path = store.paths.voice_dir(safe_id) / "train.log"

    cfg = training_config or RvcTrainingConfig(
        sample_rate=settings.rvc_sample_rate,
        epochs=settings.rvc_default_epochs,
        batch_size=settings.rvc_default_batch_size,
        f0_method=settings.rvc_f0_method,
        embedder_model=settings.rvc_embedder_model,
    )

    if trainer is None:
        resolved_applio = applio_dir or (store.paths.cache_root / "applio")
        trainer = VoiceTrainer(
            SubprocessApplioBackend(
                applio_dir=resolved_applio,
                stream_output=show_progress,
            )
        )

    profile.status = VoiceStatus.TRAINING
    profile.error = None
    store.save_voice(profile)

    progress_cb = (lambda msg: print(msg, flush=True)) if show_progress else None
    try:
        artifacts = trainer.train(
            safe_id,
            raw_dir,
            model_dir,
            config=cfg,
            log_path=log_path,
            progress_callback=progress_cb,
        )
    except Exception as exc:
        profile.status = VoiceStatus.FAILED
        profile.error = str(exc)
        store.save_voice(profile)
        raise

    profile.status = VoiceStatus.READY
    profile.sample_rate = cfg.sample_rate
    profile.model_pth = str(artifacts.pth_path)
    profile.model_index = str(artifacts.index_path)
    profile.epochs_trained = cfg.epochs
    profile.error = None
    return store.save_voice(profile)


def _load_or_init_job(
    *,
    job_id: str,
    youtube_url: str,
    voice_id: str,
    store: StateStore,
    pitch_shift: int,
    lead_gain_db: float,
    instrumental_gain_db: float,
    backing_gain_db: float,
    index_rate: float,
    rms_mix_rate: float,
    protect: float,
    f0_method: str,
    auto_tune: bool,
    vocal_presence_enhance: bool,
    isolate_lead_vocals: bool,
) -> CoverJobState:
    try:
        job = store.load_job(job_id)
        if job.isolate_lead_vocals != isolate_lead_vocals:
            _invalidate_separation(job)
            job.isolate_lead_vocals = isolate_lead_vocals

        if not auto_tune:
            rvc_changed = (
                job.auto_tune != auto_tune
                or job.voice_id != voice_id
                or job.pitch_shift != pitch_shift
                or job.index_rate != index_rate
                or job.rms_mix_rate != rms_mix_rate
                or job.protect != protect
                or job.f0_method != f0_method
            )
            mix_changed = (
                job.vocal_gain_db != lead_gain_db
                or job.instrumental_gain_db != instrumental_gain_db
                or job.backing_gain_db != backing_gain_db
                or job.vocal_presence_enhance != vocal_presence_enhance
            )
            if rvc_changed:
                _invalidate_conversion(job)
            elif mix_changed:
                _invalidate_mixing(job)

            job.voice_id = voice_id
            job.pitch_shift = pitch_shift
            job.vocal_gain_db = lead_gain_db
            job.instrumental_gain_db = instrumental_gain_db
            job.backing_gain_db = backing_gain_db
            job.index_rate = index_rate
            job.rms_mix_rate = rms_mix_rate
            job.protect = protect
            job.f0_method = f0_method
            job.auto_tune = False
            job.auto_tune_summary = None
            job.vocal_presence_enhance = vocal_presence_enhance
        else:
            job.auto_tune = True
            if job.vocal_presence_enhance != vocal_presence_enhance:
                _invalidate_mixing(job)
                job.vocal_presence_enhance = vocal_presence_enhance

        job.error = None
        return store.save_job(job)
    except FileNotFoundError:
        job = CoverJobState(
            job_id=job_id,
            youtube_url=youtube_url,
            voice_id=voice_id,
            pitch_shift=pitch_shift,
            vocal_gain_db=lead_gain_db,
            instrumental_gain_db=instrumental_gain_db,
            backing_gain_db=backing_gain_db,
            index_rate=index_rate,
            rms_mix_rate=rms_mix_rate,
            protect=protect,
            f0_method=f0_method,
            auto_tune=auto_tune,
            vocal_presence_enhance=vocal_presence_enhance,
            isolate_lead_vocals=isolate_lead_vocals,
        )
        return store.save_job(job)


def _exists_nonempty(path_str: str | None) -> bool:
    if not path_str:
        return False
    p = Path(path_str)
    return p.exists() and p.stat().st_size > 0


def _invoke_downloader(
    downloader: DownloaderFn,
    url: str,
    out_dir: Path,
    *,
    max_height: int,
    log_path: Path,
) -> YouTubeDownloadResult:
    """Call `downloader`, forwarding `max_height` when supported by its signature."""
    params = inspect.signature(downloader).parameters
    accepts_max_height = "max_height" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_max_height:
        return downloader(url, out_dir, max_height=max_height, log_path=log_path)
    return downloader(url, out_dir, log_path=log_path)


def _validate_ready_profile(profile: VoiceProfile) -> tuple[Path, Path]:
    if profile.status != VoiceStatus.READY or not profile.model_pth or not profile.model_index:
        raise ValueError(
            f"Voice profile {profile.voice_id!r} is not trained (status={profile.status})."
        )
    pth_path = Path(profile.model_pth)
    index_path = Path(profile.model_index)
    if not pth_path.exists() or not index_path.exists():
        raise FileNotFoundError(
            f"Trained model files missing for voice {profile.voice_id!r}: {pth_path}, {index_path}"
        )
    return pth_path, index_path


def generate_youtube_cover(
    youtube_url: str,
    voice_id: str | None = "auto",
    *,
    store: StateStore,
    settings: AppSettings,
    job_id: str | None = None,
    auto_tune: bool | None = None,
    vocal_presence_enhance: bool | None = None,
    pitch_shift: int = 0,
    lead_gain_db: float = 2.0,
    instrumental_gain_db: float = -1.5,
    backing_gain_db: float = 0.0,
    index_rate: float | None = None,
    rms_mix_rate: float | None = None,
    protect: float | None = None,
    isolate_lead_vocals: bool = True,
    cleanup_intermediate: bool = False,
    applio_dir: Path | None = None,
    downloader: DownloaderFn = download_youtube_video,
    separator: StemSeparator | None = None,
    converter: VoiceConverter | None = None,
    runner: CommandRunner = run_media_command,
    progress_callback: ProgressCallback | None = None,
) -> CoverJobState:
    """Run or resume the full YouTube lead-vocal cover pipeline.

    Pass `voice_id="auto"` (default) to automatically select the best trained voice model
    for the song. When `auto_tune=True` (default), analyzes the separated stems and your voice
    profile to dynamically pick optimal RVC and mixing parameters for each song.
    """
    validated_url = validate_youtube_url(youtube_url)
    use_auto_tune = settings.auto_tune_enabled if auto_tune is None else auto_tune
    use_presence_eq = (
        settings.vocal_presence_enhance
        if vocal_presence_enhance is None
        else vocal_presence_enhance
    )

    is_auto_voice = voice_id is None or voice_id.strip().lower() in {"", "auto"}
    ready_profiles: list[VoiceProfile] = []
    selected_profile: VoiceProfile | None = None
    defer_voice_selection = False

    if is_auto_voice:
        ready_profiles = list_ready_voice_profiles(store)
        if not ready_profiles:
            raise ValueError(
                "No trained voice profiles found. Prepare clips and train a voice model first."
            )
        if len(ready_profiles) == 1:
            selected_profile = ready_profiles[0]
            initial_voice_id = selected_profile.voice_id
        else:
            # Multiple trained voices available: select the best model after separating chunk 0.
            defer_voice_selection = True
            initial_voice_id = "auto"
    else:
        assert voice_id is not None
        safe_voice_id = sanitize_id(voice_id)
        selected_profile = store.load_voice(safe_voice_id)
        _validate_ready_profile(selected_profile)
        initial_voice_id = safe_voice_id

    resolved_job_id = (
        sanitize_id(job_id) if job_id else derive_job_id(validated_url, initial_voice_id)
    )
    log_path = store.paths.job_log_path(resolved_job_id)
    job = _load_or_init_job(
        job_id=resolved_job_id,
        youtube_url=validated_url,
        voice_id=initial_voice_id,
        store=store,
        pitch_shift=pitch_shift,
        lead_gain_db=lead_gain_db,
        instrumental_gain_db=instrumental_gain_db,
        backing_gain_db=backing_gain_db,
        index_rate=settings.rvc_default_index_rate if index_rate is None else index_rate,
        rms_mix_rate=settings.rvc_default_rms_mix_rate if rms_mix_rate is None else rms_mix_rate,
        protect=settings.rvc_default_protect if protect is None else protect,
        f0_method=settings.rvc_f0_method,
        auto_tune=use_auto_tune,
        vocal_presence_enhance=use_presence_eq,
        isolate_lead_vocals=isolate_lead_vocals,
    )

    sep = separator or StemSeparator(
        cache_dir=store.paths.cache_root,
        primary_model=settings.separation_model,
        fallback_model=settings.fallback_separation_model,
        karaoke_model=settings.karaoke_model,
        runner=runner,
    )
    conv = converter or VoiceConverter(
        SubprocessApplioBackend(applio_dir=applio_dir or (store.paths.cache_root / "applio"))
    )

    try:
        # 1. Download source video (capped at 1080p H.264 by default)
        if not _exists_nonempty(job.source_media_path):
            job.stage = JobStage.DOWNLOADING
            store.save_job(job)
            _notify(
                progress_callback,
                "download",
                0,
                1,
                f"Downloading YouTube video (max {settings.max_video_height}p)...",
            )
            dl = _invoke_downloader(
                downloader,
                validated_url,
                store.paths.job_source_dir(resolved_job_id),
                max_height=settings.max_video_height,
                log_path=log_path,
            )
            job.source_media_path = str(dl.media_path)
            store.save_job(job)
        _notify(progress_callback, "download", 1, 1, "Source video ready.")

        # 2. Split untouched video and uncompressed audio
        source_dir = store.paths.job_source_dir(resolved_job_id)
        if not (_exists_nonempty(job.video_only_path) and _exists_nonempty(job.audio_wav_path)):
            job.stage = JobStage.SPLITTING
            store.save_job(job)
            _notify(progress_callback, "split", 0, 1, "Splitting video stream and audio...")
            video_only, audio_wav = split_video_and_audio(
                Path(job.source_media_path),  # type: ignore[arg-type]
                source_dir / "video_only.mp4",
                source_dir / "audio.wav",
                sample_rate=settings.target_audio_sample_rate,
                log_path=log_path,
                runner=runner,
            )
            job.video_only_path = str(video_only)
            job.audio_wav_path = str(audio_wav)
            store.save_job(job)
        _notify(progress_callback, "split", 1, 1, "Video & audio split complete.")

        # 3. Chunk audio for bounded VRAM and resume checkpoints
        chunks_dir = store.paths.job_chunks_dir(resolved_job_id)
        if not job.chunks or any(not _exists_nonempty(c.raw_chunk_path) for c in job.chunks):
            job.stage = JobStage.CHUNKING
            store.save_job(job)
            _notify(progress_callback, "chunk", 0, 1, "Chunking audio for processing...")
            sliced = chunk_audio(
                Path(job.audio_wav_path),  # type: ignore[arg-type]
                chunks_dir,
                chunk_duration=float(settings.chunk_duration_seconds),
                overlap=settings.chunk_overlap_seconds,
                log_path=log_path,
                runner=runner,
            )
            existing_by_idx = {c.index: c for c in job.chunks}
            updated_chunks: list[ChunkCheckpoint] = []
            for window, chunk_path in sliced:
                prev = existing_by_idx.get(window.index)
                if prev is not None:
                    prev.raw_chunk_path = str(chunk_path)
                    updated_chunks.append(prev)
                else:
                    updated_chunks.append(
                        ChunkCheckpoint(
                            index=window.index,
                            start_seconds=window.start_seconds,
                            end_seconds=window.end_seconds,
                            raw_chunk_path=str(chunk_path),
                        )
                    )
            job.chunks = updated_chunks
            store.save_job(job)

        # 4-6. Per-chunk separation -> dynamic song auto-tune -> lead RVC conversion -> stem mixing
        pth_path: Path | None = None
        index_path: Path | None = None
        if selected_profile is not None:
            pth_path, index_path = _validate_ready_profile(selected_profile)

        autotuned_this_run = False
        total_chunks = len(job.chunks)
        for idx, chunk in enumerate(job.chunks):
            chunk_path = Path(chunk.raw_chunk_path)
            chunk_dir = chunk_path.parent

            if not (
                chunk.separated_done
                and _exists_nonempty(chunk.lead_vocals_path)
                and _exists_nonempty(chunk.instrumental_path)
            ):
                job.stage = JobStage.SEPARATING
                store.save_job(job)
                _notify(
                    progress_callback,
                    "separate",
                    idx,
                    total_chunks,
                    f"Separating chunk {idx + 1}/{total_chunks}...",
                )
                sep_res = sep.separate_chunk(
                    chunk_path,
                    chunk_dir,
                    isolate_lead_vocals=isolate_lead_vocals,
                    log_path=log_path,
                )
                chunk.all_vocals_path = str(sep_res.all_vocals_path)
                chunk.instrumental_path = str(sep_res.instrumental_path)
                chunk.lead_vocals_path = str(sep_res.lead_vocals_path)
                chunk.backing_vocals_path = (
                    str(sep_res.backing_vocals_path) if sep_res.backing_vocals_path else None
                )
                chunk.separated_done = True
                store.save_job(job)

            # Once chunk 0 stems exist, auto-select best voice model (if multiple) & auto-tune.
            if not autotuned_this_run and (defer_voice_selection or use_auto_tune):
                lead_metrics = analyze_wav_metrics(Path(chunk.lead_vocals_path))  # type: ignore[arg-type]
                if defer_voice_selection:
                    selected_profile = select_best_voice_profile(
                        ready_profiles, lead_metrics, store=store
                    )
                    pth_path, index_path = _validate_ready_profile(selected_profile)
                    if job.voice_id != selected_profile.voice_id:
                        if job.voice_id != "auto":
                            _invalidate_conversion(job)
                        job.voice_id = selected_profile.voice_id
                        store.save_job(job)

                if use_auto_tune and selected_profile is not None:
                    inst_metrics = analyze_wav_metrics(
                        Path(chunk.instrumental_path),  # type: ignore[arg-type]
                        measure_pitch=False,
                        measure_spectrum=False,
                    )
                    backing_metrics = (
                        analyze_wav_metrics(
                            Path(chunk.backing_vocals_path),
                            measure_pitch=False,
                            measure_spectrum=False,
                        )
                        if isolate_lead_vocals and chunk.backing_vocals_path
                        else None
                    )
                    voice_metrics = ensure_voice_acoustic_profile(selected_profile, store)
                    plan = plan_song_autotune(
                        lead_metrics,
                        inst_metrics,
                        backing_metrics,
                        voice_metrics,
                        base_f0_method=settings.rvc_f0_method,
                    )
                    rvc_changed = (
                        job.pitch_shift != plan.pitch_shift
                        or job.index_rate != plan.index_rate
                        or job.rms_mix_rate != plan.rms_mix_rate
                        or job.protect != plan.protect
                        or job.f0_method != plan.f0_method
                    )
                    mix_changed = (
                        job.vocal_gain_db != plan.lead_gain_db
                        or job.instrumental_gain_db != plan.instrumental_gain_db
                        or job.backing_gain_db != plan.backing_gain_db
                    )
                    if rvc_changed:
                        _invalidate_conversion(job)
                    elif mix_changed:
                        _invalidate_mixing(job)

                    job.pitch_shift = plan.pitch_shift
                    job.index_rate = plan.index_rate
                    job.rms_mix_rate = plan.rms_mix_rate
                    job.protect = plan.protect
                    job.f0_method = plan.f0_method
                    job.vocal_gain_db = plan.lead_gain_db
                    job.instrumental_gain_db = plan.instrumental_gain_db
                    job.backing_gain_db = plan.backing_gain_db
                    job.auto_tune_summary = plan.summary
                    store.save_job(job)
                    _notify(
                        progress_callback,
                        "autotune",
                        1,
                        1,
                        f"Auto-tuned ({selected_profile.voice_id}): {plan.summary}",
                    )
                autotuned_this_run = True

            assert pth_path is not None and index_path is not None
            infer_cfg = RvcInferenceConfig(
                pitch=job.pitch_shift,
                f0_method=job.f0_method,
                index_rate=job.index_rate,
                rms_mix_rate=job.rms_mix_rate,
                protect=job.protect,
                embedder_model=settings.rvc_embedder_model,
            )

            if not (chunk.converted_done and _exists_nonempty(chunk.cloned_lead_path)):
                job.stage = JobStage.CONVERTING
                store.save_job(job)
                _notify(
                    progress_callback,
                    "convert",
                    idx,
                    total_chunks,
                    f"Converting lead vocals {idx + 1}/{total_chunks}...",
                )
                cloned_path = chunk_dir / "cloned_lead.wav"
                conv.convert_chunk(
                    Path(chunk.lead_vocals_path),  # type: ignore[arg-type]
                    cloned_path,
                    pth_path=pth_path,
                    index_path=index_path,
                    config=infer_cfg,
                    log_path=log_path,
                )
                chunk.cloned_lead_path = str(cloned_path)
                chunk.converted_done = True
                store.save_job(job)

            if not (chunk.mixed_done and _exists_nonempty(chunk.mixed_chunk_path)):
                job.stage = JobStage.MIXING
                store.save_job(job)
                mixed_path = chunk_dir / "mixed.wav"
                mix_stems(
                    Path(chunk.cloned_lead_path),  # type: ignore[arg-type]
                    Path(chunk.instrumental_path),  # type: ignore[arg-type]
                    mixed_path,
                    backing_vocals=(
                        Path(chunk.backing_vocals_path)
                        if isolate_lead_vocals and chunk.backing_vocals_path
                        else None
                    ),
                    reference_lead_vocals=(
                        Path(chunk.lead_vocals_path) if chunk.lead_vocals_path else None
                    ),
                    lead_gain_db=job.vocal_gain_db,
                    instrumental_gain_db=job.instrumental_gain_db,
                    backing_gain_db=job.backing_gain_db,
                    vocal_presence_enhance=job.vocal_presence_enhance,
                    sample_rate=settings.target_audio_sample_rate,
                    log_path=log_path,
                    runner=runner,
                )
                chunk.mixed_chunk_path = str(mixed_path)
                chunk.mixed_done = True
                store.save_job(job)

            _notify(
                progress_callback,
                "chunks",
                idx + 1,
                total_chunks,
                f"Completed chunk {idx + 1}/{total_chunks}",
            )

        # 7. Stitch chunks and mux with untouched original video
        output_dir = store.paths.job_output_dir(resolved_job_id)
        if not _exists_nonempty(job.final_audio_path):
            _notify(progress_callback, "stitch", 0, 1, "Stitching final audio track...")
            final_audio = stitch_audio_chunks(
                [Path(c.mixed_chunk_path) for c in job.chunks],  # type: ignore[arg-type]
                output_dir / "final_audio.wav",
                overlap=settings.chunk_overlap_seconds,
                log_path=log_path,
                runner=runner,
            )
            job.final_audio_path = str(final_audio)
            store.save_job(job)

        if not _exists_nonempty(job.final_output_path) or job.stage != JobStage.COMPLETED:
            job.stage = JobStage.MUXING
            store.save_job(job)
            _notify(progress_callback, "mux", 0, 1, "Muxing final video...")
            final_mp4 = mux_video_and_audio(
                Path(job.video_only_path),  # type: ignore[arg-type]
                Path(job.final_audio_path),  # type: ignore[arg-type]
                output_dir / "final.mp4",
                log_path=log_path,
                runner=runner,
            )
            job.final_output_path = str(final_mp4)
            job.stage = JobStage.COMPLETED
            job.error = None
            store.save_job(job)

        if cleanup_intermediate:
            shutil.rmtree(chunks_dir, ignore_errors=True)
            shutil.rmtree(source_dir, ignore_errors=True)

        _notify(progress_callback, "done", 1, 1, f"Finished: {job.final_output_path}")
        return job
    except Exception as exc:
        job.stage = JobStage.FAILED
        job.error = str(exc)
        store.save_job(job)
        raise
