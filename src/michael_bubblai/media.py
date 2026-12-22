"""Safe ffmpeg/ffprobe helpers for splitting, chunking, crossfading, mixing, and muxing."""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import wave
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from michael_bubblai.autotune import (
    AudioMetrics,
    VocalPresenceEQ,
    analyze_wav_metrics,
    compute_vocal_presence_eq,
)


class MediaCommandError(RuntimeError):
    """Raised when an ffmpeg or ffprobe command exits non-zero."""


class MediaInfo(BaseModel):
    """Stream and duration metadata extracted via ffprobe."""

    duration_seconds: float
    has_video: bool
    has_audio: bool
    sample_rate: int | None = None
    channels: int | None = None


class ChunkWindow(BaseModel):
    """Time bounds for an overlapping audio chunk."""

    index: int
    start_seconds: float
    end_seconds: float
    overlap_with_prev: float

    @property
    def duration_seconds(self) -> float:
        return round(self.end_seconds - self.start_seconds, 6)


CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


def run_media_command(
    cmd: list[str],
    *,
    log_path: Path | None = None,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a media subprocess safely (`shell=False`) and optionally append output to a log."""
    run_env = os.environ.copy() if env is None else env.copy()
    if run_env.get("MPLBACKEND", "").startswith("module://matplotlib_inline"):
        run_env["MPLBACKEND"] = "Agg"
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        env=run_env,
        cwd=str(cwd) if cwd is not None else None,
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

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise MediaCommandError(f"Command {' '.join(cmd[:2])} failed ({proc.returncode}): {tail}")
    return proc


def probe_media(path: Path, *, runner: CommandRunner = run_media_command) -> MediaInfo:
    """Inspect a media file using ffprobe."""
    if not path.exists():
        raise FileNotFoundError(f"Media file does not exist: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = runner(cmd)
    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams", [])
    fmt = payload.get("format", {})

    has_video = any(s.get("codec_type") == "video" for s in streams)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    has_audio = audio_stream is not None

    duration_raw = fmt.get("duration") or (audio_stream or {}).get("duration") or 0.0
    sample_rate_raw = (audio_stream or {}).get("sample_rate")
    channels_raw = (audio_stream or {}).get("channels")

    return MediaInfo(
        duration_seconds=float(duration_raw),
        has_video=has_video,
        has_audio=has_audio,
        sample_rate=int(sample_rate_raw) if sample_rate_raw else None,
        channels=int(channels_raw) if channels_raw else None,
    )


def prepare_voice_clip(
    src: Path,
    dest_wav: Path,
    *,
    sample_rate: int = 44100,
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> float:
    """Validate an uploaded voice clip via ffprobe and normalize it to PCM WAV."""
    info = probe_media(src, runner=runner)
    if not info.has_audio or info.duration_seconds <= 0:
        raise ValueError(f"File {src.name} does not contain a valid audio stream.")

    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        str(dest_wav),
    ]
    runner(cmd, log_path=log_path)
    return info.duration_seconds


_EXIF_ORIENTATION_FILTERS: dict[int, str] = {
    2: "hflip",
    3: "hflip,vflip",
    4: "vflip",
    5: "transpose=0",
    6: "transpose=1",
    7: "transpose=3",
    8: "transpose=2",
}


def read_jpeg_exif_orientation(path: Path) -> int | None:
    """Read the EXIF Orientation tag (1-8) from a JPEG file header, or return None."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None

    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            break
        marker = data[pos + 1]
        pos += 2
        if marker in (0xD9, 0xDA):  # EOI / SOS
            break
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > len(data):
            break
        seg = data[pos + 2 : pos + seg_len]
        pos += seg_len
        if marker != 0xE1 or not seg.startswith(b"Exif\x00\x00"):
            continue

        tiff = seg[6:]
        if len(tiff) < 8:
            return None
        endian = "<" if tiff[:2] == b"II" else (">" if tiff[:2] == b"MM" else None)
        if endian is None:
            return None
        ifd_offset = struct.unpack(f"{endian}I", tiff[4:8])[0]
        if ifd_offset + 2 > len(tiff):
            return None
        num_entries = struct.unpack(f"{endian}H", tiff[ifd_offset : ifd_offset + 2])[0]
        entry_pos = ifd_offset + 2
        for _ in range(num_entries):
            if entry_pos + 12 > len(tiff):
                break
            tag, _, _, val_bytes = struct.unpack(f"{endian}HHI4s", tiff[entry_pos : entry_pos + 12])
            entry_pos += 12
            if tag == 0x0112:
                return int(struct.unpack(f"{endian}H", val_bytes[:2])[0])
        return None
    return None


def prepare_face_photo(
    src: Path,
    dest_png: Path,
    *,
    max_dimension: int = 1920,
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> Path:
    """Validate an uploaded face photo via ffprobe and normalize it to an upright RGB PNG."""
    info = probe_media(src, runner=runner)
    if not info.has_video:
        raise ValueError(f"File {src.name} is not a valid image.")

    dest_png.parent.mkdir(parents=True, exist_ok=True)
    filters: list[str] = []
    orientation = read_jpeg_exif_orientation(src)
    if orientation in _EXIF_ORIENTATION_FILTERS:
        filters.append(_EXIF_ORIENTATION_FILTERS[orientation])
    filters.append(
        f"scale='min({max_dimension},iw)':'min({max_dimension},ih)'"
        ":force_original_aspect_ratio=decrease"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vf",
        ",".join(filters),
        "-frames:v",
        "1",
        str(dest_png),
    ]
    runner(cmd, log_path=log_path)
    return dest_png


def split_video_and_audio(
    source_media: Path,
    video_only_out: Path,
    audio_wav_out: Path,
    *,
    sample_rate: int = 44100,
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> tuple[Path, Path]:
    """Extract muted video stream (`-c:v copy`) and uncompressed stereo WAV audio."""
    info = probe_media(source_media, runner=runner)
    if not info.has_video:
        raise ValueError(f"Source media {source_media} has no video stream.")
    if not info.has_audio:
        raise ValueError(f"Source media {source_media} has no audio stream.")

    video_only_out.parent.mkdir(parents=True, exist_ok=True)
    audio_wav_out.parent.mkdir(parents=True, exist_ok=True)

    video_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(source_media),
        "-an",
        "-c:v",
        "copy",
        str(video_only_out),
    ]
    audio_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(source_media),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        str(audio_wav_out),
    ]
    runner(video_cmd, log_path=log_path)
    runner(audio_cmd, log_path=log_path)
    return video_only_out, audio_wav_out


def compute_chunk_windows(
    total_duration: float,
    chunk_duration: float = 300.0,
    overlap: float = 2.0,
) -> list[ChunkWindow]:
    """Split `total_duration` into overlapping windows so crossfading preserves total length."""
    if total_duration <= 0:
        raise ValueError("total_duration must be positive.")
    if chunk_duration <= 0:
        raise ValueError("chunk_duration must be positive.")
    if overlap < 0 or overlap >= chunk_duration:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_duration.")

    if total_duration <= chunk_duration + overlap:
        return [
            ChunkWindow(
                index=0,
                start_seconds=0.0,
                end_seconds=round(total_duration, 6),
                overlap_with_prev=0.0,
            )
        ]

    windows: list[ChunkWindow] = []
    start = 0.0
    index = 0
    while start < total_duration:
        next_start = start + chunk_duration
        remaining_after_next = total_duration - next_start
        if remaining_after_next <= overlap:
            end = total_duration
            windows.append(
                ChunkWindow(
                    index=index,
                    start_seconds=round(start, 6),
                    end_seconds=round(end, 6),
                    overlap_with_prev=overlap if index > 0 else 0.0,
                )
            )
            break

        end = min(total_duration, next_start + overlap)
        windows.append(
            ChunkWindow(
                index=index,
                start_seconds=round(start, 6),
                end_seconds=round(end, 6),
                overlap_with_prev=overlap if index > 0 else 0.0,
            )
        )
        start = next_start
        index += 1

    return windows


def chunk_audio(
    audio_wav: Path,
    chunks_dir: Path,
    *,
    chunk_duration: float = 300.0,
    overlap: float = 2.0,
    total_duration: float | None = None,
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> list[tuple[ChunkWindow, Path]]:
    """Slice `audio_wav` into overlapping WAV chunks inside `chunks_dir`."""
    duration = (
        total_duration
        if total_duration is not None
        else probe_media(audio_wav, runner=runner).duration_seconds
    )
    windows = compute_chunk_windows(duration, chunk_duration=chunk_duration, overlap=overlap)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    results: list[tuple[ChunkWindow, Path]] = []
    for window in windows:
        chunk_dir = chunks_dir / f"chunk_{window.index:04d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunk_path = chunk_dir / "raw.wav"
        if not chunk_path.exists():
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{window.start_seconds:.6f}",
                "-t",
                f"{window.duration_seconds:.6f}",
                "-i",
                str(audio_wav),
                "-acodec",
                "pcm_s16le",
                str(chunk_path),
            ]
            runner(cmd, log_path=log_path)
        results.append((window, chunk_path))
    return results


def build_acrossfade_filter(num_chunks: int, overlap: float) -> str:
    """Build an ffmpeg filter_complex graph that crossfade-stitches N chunks seamlessly."""
    if num_chunks < 2:
        raise ValueError("Need at least 2 chunks to build an acrossfade filter.")
    stages: list[str] = []
    prev_label = "0:a"
    for idx in range(1, num_chunks):
        out_label = f"a{idx}"
        stages.append(
            f"[{prev_label}][{idx}:a]acrossfade=d={overlap:.6f}:c1=tri:c2=tri[{out_label}]"
        )
        prev_label = out_label
    return ";".join(stages)


def stitch_audio_chunks(
    chunk_paths: list[Path],
    output_wav: Path,
    *,
    overlap: float = 2.0,
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> Path:
    """Crossfade-stitch ordered audio chunks into a single continuous WAV file."""
    if not chunk_paths:
        raise ValueError("chunk_paths must not be empty.")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if len(chunk_paths) == 1:
        shutil.copy2(chunk_paths[0], output_wav)
        return output_wav

    if overlap <= 0:
        cmd = ["ffmpeg", "-y"]
        for path in chunk_paths:
            cmd.extend(["-i", str(path)])
        inputs = "".join(f"[{i}:a]" for i in range(len(chunk_paths)))
        cmd.extend(
            [
                "-filter_complex",
                f"{inputs}concat=n={len(chunk_paths)}:v=0:a=1[out]",
                "-map",
                "[out]",
                "-acodec",
                "pcm_s16le",
                str(output_wav),
            ]
        )
        runner(cmd, log_path=log_path)
        return output_wav

    filter_graph = build_acrossfade_filter(len(chunk_paths), overlap)
    last_label = f"[a{len(chunk_paths) - 1}]"
    cmd = ["ffmpeg", "-y"]
    for path in chunk_paths:
        cmd.extend(["-i", str(path)])
    cmd.extend(
        [
            "-filter_complex",
            filter_graph,
            "-map",
            last_label,
            "-acodec",
            "pcm_s16le",
            str(output_wav),
        ]
    )
    runner(cmd, log_path=log_path)
    return output_wav


_MEAN_VOLUME_RE = re.compile(r"mean_volume:\s*([-+]?\d+(?:\.\d+)?)\s*dB")


def measure_mean_volume_db(path: Path) -> float | None:
    """Measure mean audio volume in dB via `ffmpeg -af volumedetect`, or None if unavailable."""
    if not path.exists() or shutil.which("ffmpeg") is None:
        return None
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    match = _MEAN_VOLUME_RE.search(proc.stderr or "")
    return float(match.group(1)) if match else None


def _is_mono_wav(path: Path) -> bool:
    """Return True if `path` is a valid mono WAV file."""
    if not path.exists():
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getnchannels() == 1
    except (wave.Error, OSError, EOFError):
        return False


def mix_stems(
    lead_vocals: Path,
    instrumental: Path,
    output_wav: Path,
    *,
    backing_vocals: Path | None = None,
    reference_lead_vocals: Path | None = None,
    lead_gain_db: float = 0.0,
    instrumental_gain_db: float = 0.0,
    backing_gain_db: float = 0.0,
    vocal_presence_enhance: bool = False,
    vocal_presence_eq: VocalPresenceEQ | None = None,
    sample_rate: int = 44100,
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> Path:
    """Mix cloned lead vocals, optional backing vocals, and instrumental without clipping.

    When `reference_lead_vocals` is provided, automatically compensates for active vocal loudness
    differences between the original and converted lead stems before applying `lead_gain_db`.
    Mono WAV inputs are duplicated cleanly (`pan=stereo|c0=c0|c1=c0`) to avoid FFmpeg's -3 dB
    mono-to-stereo pan attenuation. When `vocal_presence_enhance` is enabled, applies a dynamic
    presence EQ + gentle vocal compression chain so the user's voice cuts through dense mixes.
    """
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    need_spectrum = vocal_presence_enhance and vocal_presence_eq is None
    lead_metrics: AudioMetrics | None = analyze_wav_metrics(
        lead_vocals, measure_pitch=False, measure_spectrum=need_spectrum
    )
    ref_metrics: AudioMetrics | None = (
        analyze_wav_metrics(
            reference_lead_vocals, measure_pitch=False, measure_spectrum=need_spectrum
        )
        if reference_lead_vocals is not None
        else None
    )

    effective_lead_gain_db = lead_gain_db
    if reference_lead_vocals is not None:
        if (
            ref_metrics is not None
            and lead_metrics is not None
            and ref_metrics.active_rms_db > -70.0
            and lead_metrics.active_rms_db > -70.0
        ):
            auto_gain = max(
                -12.0, min(15.0, ref_metrics.active_rms_db - lead_metrics.active_rms_db)
            )
            effective_lead_gain_db += auto_gain
        else:
            ref_db = measure_mean_volume_db(reference_lead_vocals)
            lead_db = measure_mean_volume_db(lead_vocals)
            if ref_db is not None and lead_db is not None and ref_db > -70.0 and lead_db > -70.0:
                auto_gain = max(-12.0, min(15.0, ref_db - lead_db))
                effective_lead_gain_db += auto_gain

    resolved_eq = vocal_presence_eq
    if resolved_eq is None and vocal_presence_enhance:
        inst_metrics = analyze_wav_metrics(
            instrumental, measure_pitch=False, measure_spectrum=False
        )
        resolved_eq = compute_vocal_presence_eq(lead_metrics, ref_metrics, inst_metrics)

    inputs: list[tuple[Path, float]] = [
        (lead_vocals, effective_lead_gain_db),
        (instrumental, instrumental_gain_db),
    ]
    if backing_vocals is not None:
        inputs.append((backing_vocals, backing_gain_db))

    cmd = ["ffmpeg", "-y"]
    filter_parts: list[str] = []
    mix_labels: list[str] = []

    for idx, (stem_path, gain_db) in enumerate(inputs):
        cmd.extend(["-i", str(stem_path)])
        label = f"s{idx}"
        stereo_filter = (
            "pan=stereo|c0=c0|c1=c0"
            if _is_mono_wav(stem_path)
            else "aformat=channel_layouts=stereo"
        )
        chain = [f"aresample={sample_rate}", stereo_filter]
        if idx == 0 and resolved_eq is not None:
            chain.extend(resolved_eq.to_ffmpeg_filters())
        chain.append(f"volume={gain_db:+.2f}dB")
        filter_parts.append(f"[{idx}:a]{','.join(chain)}[{label}]")
        mix_labels.append(f"[{label}]")

    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(inputs)}:duration=longest:normalize=0,"
        "alimiter=limit=0.98:attack=5:release=50[out]"
    )

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[out]",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            str(output_wav),
        ]
    )
    runner(cmd, log_path=log_path)
    return output_wav


def mux_video_and_audio(
    video_only: Path,
    audio_wav: Path,
    output_mp4: Path,
    *,
    audio_bitrate: str = "192k",
    log_path: Path | None = None,
    runner: CommandRunner = run_media_command,
) -> Path:
    """Combine untouched video stream (`-c:v copy`) with mixed audio encoded as AAC."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_only),
        "-i",
        str(audio_wav),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        audio_bitrate,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    runner(cmd, log_path=log_path)
    return output_mp4
