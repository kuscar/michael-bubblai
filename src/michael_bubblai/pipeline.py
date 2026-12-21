"""End-to-end orchestration for voice training and resumable long-form cover jobs."""

from __future__ import annotations

import hashlib
import shutil
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from michael_bubblai.bootstrap import detect_gpu_indices
from michael_bubblai.config import AppSettings, sanitize_filename, sanitize_id
from michael_bubblai.face_engine import (
    FaceSwapConfig,
    FaceSwapper,
    SubprocessFaceFusionBackend,
)
from michael_bubblai.media import (
    CommandRunner,
    chunk_audio,
    mix_stems,
    mux_video_and_audio,
    prepare_face_photo,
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
    FaceProfile,
    FaceStatus,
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

    profile = VoiceProfile(
        voice_id=safe_id,
        display_name=display_name.strip() or safe_id,
        status=VoiceStatus.CLIPS_READY,
        sample_rate=settings.rvc_sample_rate,
        clip_files=prepared_names,
        total_duration_seconds=round(total_duration, 3),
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


def prepare_face_profile(
    face_id: str,
    display_name: str,
    photo_paths: list[Path],
    *,
    store: StateStore,
    settings: AppSettings,
    validate_faces: bool = True,
    face_swapper: FaceSwapper | None = None,
    facefusion_dir: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> FaceProfile:
    """Validate and normalize reference face photos into a reusable FaceFusion face profile."""
    if not photo_paths:
        raise ValueError("Provide at least one photo to prepare a face profile.")

    safe_id = sanitize_id(face_id)
    raw_dir = store.paths.face_raw_dir(safe_id)
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_path = store.paths.face_dir(safe_id) / "prepare.log"

    profile = FaceProfile(
        face_id=safe_id,
        display_name=display_name.strip() or safe_id,
        status=FaceStatus.PREPARING,
    )
    store.save_face(profile)

    try:
        prepared_paths: list[Path] = []
        for idx, src in enumerate(photo_paths):
            if not src.exists():
                raise FileNotFoundError(f"Face photo not found: {src}")
            dest_name = f"{idx:03d}_{sanitize_filename(src.stem)}.png"
            dest_path = raw_dir / dest_name
            prepare_face_photo(src, dest_path, log_path=log_path, runner=runner)
            prepared_paths.append(dest_path)

        rejected_names: list[str] = []
        valid_paths = prepared_paths
        if validate_faces:
            swapper = face_swapper or FaceSwapper(
                SubprocessFaceFusionBackend(
                    facefusion_dir=facefusion_dir or (store.paths.cache_root / "facefusion")
                )
            )
            validation = swapper.validate_source_photos(prepared_paths, log_path=log_path)
            valid_paths = validation.valid_photos
            rejected_names = [p.name for p in validation.rejected_photos]
            for rejected in validation.rejected_photos:
                if rejected.exists():
                    rejected.unlink()

        if not valid_paths:
            raise ValueError(
                f"No detectable faces found in the {len(photo_paths)} photo(s) provided for "
                f"{safe_id!r}. Upload clearer front-facing photos."
            )

        profile.status = FaceStatus.READY
        profile.photo_files = [p.name for p in valid_paths]
        profile.rejected_files = rejected_names
        profile.valid_face_count = len(valid_paths)
        profile.error = None
        return store.save_face(profile)
    except Exception as exc:
        profile.status = FaceStatus.FAILED
        profile.error = str(exc)
        store.save_face(profile)
        raise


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
    isolate_lead_vocals: bool,
    face_id: str | None = None,
    face_swap_config: FaceSwapConfig | None = None,
) -> CoverJobState:
    face_enabled = face_id is not None
    try:
        job = store.load_job(job_id)
        if job.face_id != face_id:
            job.face_swap_done = False
            job.swapped_video_path = None
        job.pitch_shift = pitch_shift
        job.vocal_gain_db = lead_gain_db
        job.instrumental_gain_db = instrumental_gain_db
        job.backing_gain_db = backing_gain_db
        job.index_rate = index_rate
        job.rms_mix_rate = rms_mix_rate
        job.protect = protect
        job.isolate_lead_vocals = isolate_lead_vocals
        job.face_id = face_id
        job.face_swap_enabled = face_enabled
        if face_swap_config is not None:
            job.face_selector_mode = face_swap_config.selector_mode
            job.face_swapper_model = face_swap_config.swapper_model
            job.face_enhancer_enabled = face_swap_config.enhancer_enabled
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
            isolate_lead_vocals=isolate_lead_vocals,
            face_id=face_id,
            face_swap_enabled=face_enabled,
            face_selector_mode=(
                face_swap_config.selector_mode if face_swap_config is not None else "many"
            ),
            face_swapper_model=(
                face_swap_config.swapper_model
                if face_swap_config is not None
                else "hyperswap_1a_256"
            ),
            face_enhancer_enabled=(
                face_swap_config.enhancer_enabled if face_swap_config is not None else True
            ),
        )
        return store.save_job(job)


def _exists_nonempty(path_str: str | None) -> bool:
    if not path_str:
        return False
    p = Path(path_str)
    return p.exists() and p.stat().st_size > 0


def _build_default_face_config(settings: AppSettings) -> FaceSwapConfig:
    return FaceSwapConfig(
        swapper_model=settings.face_swapper_model,
        pixel_boost=settings.face_swapper_pixel_boost,
        swapper_weight=settings.face_swapper_weight,
        enhancer_enabled=settings.face_enhancer_enabled,
        enhancer_model=settings.face_enhancer_model,
        enhancer_blend=settings.face_enhancer_blend,
        selector_mode=settings.face_selector_mode,  # type: ignore[arg-type]
        occluder_model=settings.face_occluder_model,
        mask_types=list(settings.face_mask_types),
        execution_thread_count=settings.face_execution_thread_count,
        video_memory_strategy=settings.face_video_memory_strategy,  # type: ignore[arg-type]
        output_video_preset=settings.face_output_video_preset,
        output_video_quality=settings.face_output_video_quality,
    )


def generate_youtube_cover(
    youtube_url: str,
    voice_id: str,
    *,
    store: StateStore,
    settings: AppSettings,
    job_id: str | None = None,
    pitch_shift: int = 0,
    lead_gain_db: float = 0.0,
    instrumental_gain_db: float = 0.0,
    backing_gain_db: float = 0.0,
    index_rate: float | None = None,
    rms_mix_rate: float | None = None,
    protect: float | None = None,
    isolate_lead_vocals: bool = True,
    face_id: str | None = None,
    face_swap_config: FaceSwapConfig | None = None,
    parallel_audio_video: bool | None = None,
    cleanup_intermediate: bool = False,
    applio_dir: Path | None = None,
    facefusion_dir: Path | None = None,
    downloader: DownloaderFn = download_youtube_video,
    separator: StemSeparator | None = None,
    converter: VoiceConverter | None = None,
    face_swapper: FaceSwapper | None = None,
    runner: CommandRunner = run_media_command,
    progress_callback: ProgressCallback | None = None,
) -> CoverJobState:
    """Run or resume the full YouTube lead-vocal cover (and optional video face-swap) pipeline."""
    validated_url = validate_youtube_url(youtube_url)
    safe_voice_id = sanitize_id(voice_id)
    profile = store.load_voice(safe_voice_id)
    if profile.status != VoiceStatus.READY or not profile.model_pth or not profile.model_index:
        raise ValueError(
            f"Voice profile {safe_voice_id!r} is not trained (status={profile.status})."
        )

    pth_path = Path(profile.model_pth)
    index_path = Path(profile.model_index)
    if not pth_path.exists() or not index_path.exists():
        raise FileNotFoundError(
            f"Trained model files missing for voice {safe_voice_id!r}: {pth_path}, {index_path}"
        )

    safe_face_id: str | None = None
    face_photo_paths: list[Path] = []
    resolved_face_cfg: FaceSwapConfig | None = None
    if face_id is not None:
        safe_face_id = sanitize_id(face_id)
        face_profile = store.load_face(safe_face_id)
        if face_profile.status != FaceStatus.READY or not face_profile.photo_files:
            raise ValueError(
                f"Face profile {safe_face_id!r} is not ready (status={face_profile.status})."
            )
        face_raw_dir = store.paths.face_raw_dir(safe_face_id)
        face_photo_paths = [face_raw_dir / name for name in face_profile.photo_files]
        missing_photos = [p for p in face_photo_paths if not p.exists()]
        if missing_photos:
            raise FileNotFoundError(
                f"Reference face photo(s) missing for profile {safe_face_id!r}: {missing_photos}"
            )
        resolved_face_cfg = (
            face_swap_config.model_copy(deep=True)
            if face_swap_config is not None
            else _build_default_face_config(settings)
        )

    resolved_job_id = sanitize_id(job_id) if job_id else derive_job_id(validated_url, safe_voice_id)
    log_path = store.paths.job_log_path(resolved_job_id)
    job = _load_or_init_job(
        job_id=resolved_job_id,
        youtube_url=validated_url,
        voice_id=safe_voice_id,
        store=store,
        pitch_shift=pitch_shift,
        lead_gain_db=lead_gain_db,
        instrumental_gain_db=instrumental_gain_db,
        backing_gain_db=backing_gain_db,
        index_rate=settings.rvc_default_index_rate if index_rate is None else index_rate,
        rms_mix_rate=settings.rvc_default_rms_mix_rate if rms_mix_rate is None else rms_mix_rate,
        protect=settings.rvc_default_protect if protect is None else protect,
        isolate_lead_vocals=isolate_lead_vocals,
        face_id=safe_face_id,
        face_swap_config=resolved_face_cfg,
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
    swapper: FaceSwapper | None = None
    if safe_face_id is not None:
        swapper = face_swapper or FaceSwapper(
            SubprocessFaceFusionBackend(
                facefusion_dir=facefusion_dir or (store.paths.cache_root / "facefusion")
            )
        )

    state_lock = threading.Lock()

    def _save_job_locked() -> None:
        with state_lock:
            store.save_job(job)

    try:
        # 1. Download source video
        if not _exists_nonempty(job.source_media_path):
            job.stage = JobStage.DOWNLOADING
            _save_job_locked()
            _notify(progress_callback, "download", 0, 1, "Downloading YouTube video...")
            dl = downloader(
                validated_url,
                store.paths.job_source_dir(resolved_job_id),
                log_path=log_path,
            )
            job.source_media_path = str(dl.media_path)
            _save_job_locked()
        _notify(progress_callback, "download", 1, 1, "Source video ready.")

        # 2. Split untouched video and uncompressed audio
        source_dir = store.paths.job_source_dir(resolved_job_id)
        if not (_exists_nonempty(job.video_only_path) and _exists_nonempty(job.audio_wav_path)):
            job.stage = JobStage.SPLITTING
            _save_job_locked()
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
            _save_job_locked()
        _notify(progress_callback, "split", 1, 1, "Video & audio split complete.")

        chunks_dir = store.paths.job_chunks_dir(resolved_job_id)
        face_dir = store.paths.job_face_dir(resolved_job_id)
        output_dir = store.paths.job_output_dir(resolved_job_id)

        def _run_audio_branch() -> None:
            if _exists_nonempty(job.final_audio_path):
                _notify(progress_callback, "stitch", 1, 1, "Final audio already cached.")
                return

            if not job.chunks or any(not _exists_nonempty(c.raw_chunk_path) for c in job.chunks):
                job.stage = JobStage.CHUNKING
                _save_job_locked()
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
                _save_job_locked()

            infer_cfg = RvcInferenceConfig(
                pitch=pitch_shift,
                f0_method=settings.rvc_f0_method,
                index_rate=job.index_rate,
                rms_mix_rate=job.rms_mix_rate,
                protect=job.protect,
                embedder_model=settings.rvc_embedder_model,
            )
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
                    _save_job_locked()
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
                    _save_job_locked()

                if not (chunk.converted_done and _exists_nonempty(chunk.cloned_lead_path)):
                    job.stage = JobStage.CONVERTING
                    _save_job_locked()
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
                    _save_job_locked()

                if not (chunk.mixed_done and _exists_nonempty(chunk.mixed_chunk_path)):
                    job.stage = JobStage.MIXING
                    _save_job_locked()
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
                        lead_gain_db=lead_gain_db,
                        instrumental_gain_db=instrumental_gain_db,
                        backing_gain_db=backing_gain_db,
                        sample_rate=settings.target_audio_sample_rate,
                        log_path=log_path,
                        runner=runner,
                    )
                    chunk.mixed_chunk_path = str(mixed_path)
                    chunk.mixed_done = True
                    _save_job_locked()

                _notify(
                    progress_callback,
                    "chunks",
                    idx + 1,
                    total_chunks,
                    f"Completed chunk {idx + 1}/{total_chunks}",
                )

            _notify(progress_callback, "stitch", 0, 1, "Stitching final audio track...")
            final_audio = stitch_audio_chunks(
                [Path(c.mixed_chunk_path) for c in job.chunks],  # type: ignore[arg-type]
                output_dir / "final_audio.wav",
                overlap=settings.chunk_overlap_seconds,
                log_path=log_path,
                runner=runner,
            )
            job.final_audio_path = str(final_audio)
            _save_job_locked()

        def _run_video_face_swap_branch() -> None:
            if safe_face_id is None or swapper is None or resolved_face_cfg is None:
                return
            if job.face_swap_done and _exists_nonempty(job.swapped_video_path):
                _notify(progress_callback, "face_swap", 1, 1, "Swapped video already cached.")
                return

            job.stage = JobStage.FACE_SWAPPING
            _save_job_locked()
            _notify(
                progress_callback,
                "face_swap",
                0,
                1,
                f"Swapping faces ({resolved_face_cfg.selector_mode}) with {safe_face_id!r}...",
            )
            swapped_out = face_dir / "swapped_video.mp4"
            swapped_path = swapper.swap_video(
                face_photo_paths,
                Path(job.video_only_path),  # type: ignore[arg-type]
                swapped_out,
                config=resolved_face_cfg,
                work_dir=face_dir / "work",
                log_path=log_path,
            )
            job.swapped_video_path = str(swapped_path)
            job.face_swap_done = True
            _save_job_locked()
            _notify(progress_callback, "face_swap", 1, 1, "Video face swap complete.")

        # 3-6. Run audio voice-cloning and video face-swapping (in parallel on multi-GPU rigs)
        needs_audio = not _exists_nonempty(job.final_audio_path)
        needs_face_swap = safe_face_id is not None and not (
            job.face_swap_done and _exists_nonempty(job.swapped_video_path)
        )
        gpu_indices = detect_gpu_indices()
        run_in_parallel = (
            parallel_audio_video if parallel_audio_video is not None else len(gpu_indices) >= 2
        )
        if run_in_parallel and needs_audio and needs_face_swap and resolved_face_cfg is not None:
            if resolved_face_cfg.execution_device_id is None and len(gpu_indices) >= 2:
                # Audio separation/RVC defaults to CUDA device 0; assign the other GPU to video.
                alt_gpu = next((idx for idx in gpu_indices if idx != "0"), gpu_indices[0])
                resolved_face_cfg.execution_device_id = alt_gpu
            with ThreadPoolExecutor(max_workers=2) as pool:
                audio_future = pool.submit(_run_audio_branch)
                video_future = pool.submit(_run_video_face_swap_branch)
                audio_future.result()
                video_future.result()
        else:
            _run_audio_branch()
            _run_video_face_swap_branch()

        # 7. Mux final video (swapped video when enabled, otherwise untouched original) + audio
        selected_video_path = (
            job.swapped_video_path
            if (safe_face_id is not None and _exists_nonempty(job.swapped_video_path))
            else job.video_only_path
        )
        mux_required = (
            not _exists_nonempty(job.final_output_path)
            or job.stage != JobStage.COMPLETED
            or job.muxed_video_path != selected_video_path
        )
        if mux_required:
            job.stage = JobStage.MUXING
            _save_job_locked()
            _notify(progress_callback, "mux", 0, 1, "Muxing final video...")
            final_mp4 = mux_video_and_audio(
                Path(selected_video_path),  # type: ignore[arg-type]
                Path(job.final_audio_path),  # type: ignore[arg-type]
                output_dir / "final.mp4",
                log_path=log_path,
                runner=runner,
            )
            job.muxed_video_path = selected_video_path
            job.final_output_path = str(final_mp4)
            job.stage = JobStage.COMPLETED
            job.error = None
            _save_job_locked()

        if cleanup_intermediate:
            shutil.rmtree(chunks_dir, ignore_errors=True)
            shutil.rmtree(face_dir, ignore_errors=True)
            shutil.rmtree(source_dir, ignore_errors=True)

        _notify(progress_callback, "done", 1, 1, f"Finished: {job.final_output_path}")
        return job
    except Exception as exc:
        job.stage = JobStage.FAILED
        job.error = str(exc)
        _save_job_locked()
        raise


def apply_face_swap_to_job(
    job_id: str,
    face_id: str,
    *,
    store: StateStore,
    settings: AppSettings,
    face_swap_config: FaceSwapConfig | None = None,
    face_swapper: FaceSwapper | None = None,
    facefusion_dir: Path | None = None,
    runner: CommandRunner = run_media_command,
    progress_callback: ProgressCallback | None = None,
) -> CoverJobState:
    """Apply face swapping onto an existing cover job, reusing its cached audio and video."""
    existing = store.load_job(job_id)
    return generate_youtube_cover(
        existing.youtube_url,
        existing.voice_id,
        store=store,
        settings=settings,
        job_id=existing.job_id,
        pitch_shift=existing.pitch_shift,
        lead_gain_db=existing.vocal_gain_db,
        instrumental_gain_db=existing.instrumental_gain_db,
        backing_gain_db=existing.backing_gain_db,
        index_rate=existing.index_rate,
        rms_mix_rate=existing.rms_mix_rate,
        protect=existing.protect,
        isolate_lead_vocals=existing.isolate_lead_vocals,
        face_id=face_id,
        face_swap_config=face_swap_config,
        face_swapper=face_swapper,
        facefusion_dir=facefusion_dir,
        runner=runner,
        progress_callback=progress_callback,
    )
