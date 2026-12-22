"""Tests for ffmpeg/ffprobe media splitting, overlapping chunking, mixing, and muxing."""

import json
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from michael_bubblai.media import (
    build_acrossfade_filter,
    chunk_audio,
    compute_chunk_windows,
    mix_stems,
    mux_video_and_audio,
    prepare_face_photo,
    probe_media,
    read_jpeg_exif_orientation,
    split_video_and_audio,
    stitch_audio_chunks,
)


def _ok_proc(stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def test_compute_chunk_windows_short_and_exact_stitch_math() -> None:
    short = compute_chunk_windows(120.0, chunk_duration=300.0, overlap=2.0)
    assert len(short) == 1
    assert short[0].start_seconds == 0.0
    assert short[0].end_seconds == 120.0

    # 1-hour (3600s) with 300s chunks + 2s overlap -> 12 chunks, total stitched length == 3600s
    one_hour = compute_chunk_windows(3600.0, chunk_duration=300.0, overlap=2.0)
    assert len(one_hour) == 12
    assert one_hour[0].start_seconds == 0.0
    assert one_hour[0].end_seconds == 302.0
    assert one_hour[1].start_seconds == 300.0
    assert one_hour[1].end_seconds == 602.0
    assert one_hour[-1].end_seconds == 3600.0

    stitched_total = sum(w.duration_seconds for w in one_hour) - 2.0 * (len(one_hour) - 1)
    assert stitched_total == pytest.approx(3600.0)


def test_compute_chunk_windows_avoids_tiny_trailing_chunk() -> None:
    # 601s with 300s + 2s overlap: remainder after 600s is 1s <= overlap, so extend chunk 1 to 601s
    windows = compute_chunk_windows(601.0, chunk_duration=300.0, overlap=2.0)
    assert len(windows) == 2
    assert (windows[0].start_seconds, windows[0].end_seconds) == (0.0, 302.0)
    assert (windows[1].start_seconds, windows[1].end_seconds) == (300.0, 601.0)
    stitched_total = sum(w.duration_seconds for w in windows) - 2.0
    assert stitched_total == pytest.approx(601.0)


def test_probe_and_split_video_and_audio(tmp_path: Path) -> None:
    src = tmp_path / "source.mp4"
    src.write_bytes(b"mp4")
    recorded_cmds: list[list[str]] = []

    probe_json = json.dumps(
        {
            "format": {"duration": "65.5"},
            "streams": [
                {"codec_type": "video"},
                {"codec_type": "audio", "sample_rate": "48000", "channels": 2},
            ],
        }
    )

    def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        if cmd[0] == "ffprobe":
            return _ok_proc(probe_json)
        return _ok_proc()

    info = probe_media(src, runner=fake_runner)
    assert info.duration_seconds == 65.5
    assert info.has_video and info.has_audio
    assert info.sample_rate == 48000

    video_out = tmp_path / "video_only.mp4"
    audio_out = tmp_path / "audio.wav"
    split_video_and_audio(src, video_out, audio_out, sample_rate=44100, runner=fake_runner)

    video_cmd = recorded_cmds[2]
    audio_cmd = recorded_cmds[3]
    assert "-an" in video_cmd and "copy" in video_cmd
    assert "-vn" in audio_cmd and "pcm_s16le" in audio_cmd


def test_chunk_and_stitch_audio_commands(tmp_path: Path) -> None:
    audio_wav = tmp_path / "audio.wav"
    audio_wav.write_bytes(b"wav")
    chunks_dir = tmp_path / "chunks"
    cmds: list[list[str]] = []

    def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"chunk")
        return _ok_proc()

    chunks = chunk_audio(
        audio_wav,
        chunks_dir,
        chunk_duration=300.0,
        overlap=2.0,
        total_duration=650.0,
        runner=fake_runner,
    )
    assert len(chunks) == 3
    assert len(cmds) == 3

    stitched = stitch_audio_chunks(
        [path for _, path in chunks],
        tmp_path / "stitched.wav",
        overlap=2.0,
        runner=fake_runner,
    )
    assert stitched.exists()
    assert "acrossfade=d=2.000000:c1=tri:c2=tri" in build_acrossfade_filter(3, 2.0)


def test_mix_stems_includes_backing_vocals_and_limiter(tmp_path: Path) -> None:
    lead = tmp_path / "lead.wav"
    backing = tmp_path / "backing.wav"
    inst = tmp_path / "inst.wav"
    out = tmp_path / "mixed.wav"
    for p in (lead, backing, inst):
        p.write_bytes(b"wav")

    cmds: list[list[str]] = []

    def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return _ok_proc()

    mix_stems(
        lead,
        inst,
        out,
        backing_vocals=backing,
        lead_gain_db=1.5,
        instrumental_gain_db=-1.0,
        backing_gain_db=0.0,
        runner=fake_runner,
    )
    cmd_str = " ".join(cmds[0])
    assert "amix=inputs=3:duration=longest:normalize=0" in cmd_str
    assert "alimiter=limit=0.98" in cmd_str


def test_mix_stems_auto_matches_reference_vocal_loudness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lead = tmp_path / "cloned_lead.wav"
    ref_lead = tmp_path / "orig_lead.wav"
    inst = tmp_path / "inst.wav"
    out = tmp_path / "mixed.wav"
    for p in (lead, ref_lead, inst):
        p.write_bytes(b"wav")

    volumes = {ref_lead: -18.5, lead: -27.0}
    monkeypatch.setattr(
        "michael_bubblai.media.measure_mean_volume_db",
        lambda path: volumes.get(path),
    )

    cmds: list[list[str]] = []

    def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return _ok_proc()

    mix_stems(
        lead,
        inst,
        out,
        reference_lead_vocals=ref_lead,
        lead_gain_db=2.0,
        instrumental_gain_db=-1.5,
        runner=fake_runner,
    )
    cmd_str = " ".join(cmds[0])
    # -18.5 - (-27.0) = +8.5 auto gain + 2.0 user trim = +10.50 dB
    assert "volume=+10.50dB[s0]" in cmd_str
    assert "volume=-1.50dB[s1]" in cmd_str
    assert "aformat=channel_layouts=stereo" in cmd_str


def test_mix_stems_uses_lossless_mono_pan_and_presence_eq(tmp_path: Path) -> None:
    import array
    import math
    import wave

    def _make_wav(path: Path, channels: int, amp: float) -> None:
        samples = array.array("h")
        for i in range(4000):
            v = int(amp * 32767 * math.sin(2.0 * math.pi * 220.0 * i / 16000))
            for _ in range(channels):
                samples.append(v)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(samples.tobytes())

    lead = tmp_path / "cloned_lead.wav"
    ref_lead = tmp_path / "orig_lead.wav"
    inst = tmp_path / "inst.wav"
    out = tmp_path / "mixed.wav"
    _make_wav(lead, channels=1, amp=0.1)
    _make_wav(ref_lead, channels=2, amp=0.2)
    _make_wav(inst, channels=2, amp=0.2)

    cmds: list[list[str]] = []

    def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return _ok_proc()

    mix_stems(
        lead,
        inst,
        out,
        reference_lead_vocals=ref_lead,
        lead_gain_db=2.0,
        vocal_presence_enhance=True,
        runner=fake_runner,
    )
    cmd_str = " ".join(cmds[0])
    assert "pan=stereo|c0=c0|c1=c0" in cmd_str
    assert "highpass=f=85" in cmd_str
    assert "acompressor=" in cmd_str
    # amp 0.2 vs 0.1 -> ~+6.02 dB active RMS compensation + 2.0 user gain = ~+8.02 dB
    assert "volume=+8.0" in cmd_str


def test_mux_video_and_audio_stream_copies_video(tmp_path: Path) -> None:
    video = tmp_path / "video_only.mp4"
    audio = tmp_path / "final.wav"
    out = tmp_path / "final.mp4"
    video.write_bytes(b"v")
    audio.write_bytes(b"a")

    cmds: list[list[str]] = []

    def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return _ok_proc()

    mux_video_and_audio(video, audio, out, runner=fake_runner)
    cmd = cmds[0]
    assert "-c:v" in cmd and cmd[cmd.index("-c:v") + 1] == "copy"
    assert "-shortest" in cmd
    assert "aac" in cmd


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe binaries required for real media smoke test",
)
def test_real_ffmpeg_split_chunk_mix_stitch_and_mux(tmp_path: Path) -> None:
    """Smoke-test real ffmpeg/ffprobe on a generated 5-second synthetic MP4."""
    src_mp4 = tmp_path / "synthetic.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=firebrick:s=160x120:d=5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    video_only, audio_wav = split_video_and_audio(
        src_mp4,
        tmp_path / "video_only.mp4",
        tmp_path / "audio.wav",
        sample_rate=44100,
    )
    chunks = chunk_audio(
        audio_wav,
        tmp_path / "chunks",
        chunk_duration=2.5,
        overlap=0.5,
    )
    assert len(chunks) == 2

    mixed_chunks: list[Path] = []
    for window, chunk_path in chunks:
        mixed_out = tmp_path / "chunks" / f"mixed_{window.index}.wav"
        mix_stems(chunk_path, chunk_path, mixed_out, backing_gain_db=-3.0)
        mixed_chunks.append(mixed_out)

    stitched = stitch_audio_chunks(mixed_chunks, tmp_path / "final_audio.wav", overlap=0.5)
    final_mp4 = mux_video_and_audio(video_only, stitched, tmp_path / "final.mp4")

    final_info = probe_media(final_mp4)
    assert final_info.has_video and final_info.has_audio
    assert 4.4 <= final_info.duration_seconds <= 5.5


def test_read_jpeg_exif_orientation_and_prepare_face_photo(tmp_path: Path) -> None:
    # Build minimal valid JPEG with APP1 Exif little-endian TIFF header & Orientation=8
    tiff = (
        b"II"
        + struct.pack("<HI", 42, 8)
        + struct.pack("<H", 1)
        + struct.pack("<HHIHH", 0x0112, 3, 1, 8, 0)
        + struct.pack("<I", 0)
    )
    app1_payload = b"Exif\x00\x00" + tiff
    jpeg = (
        b"\xff\xd8\xff\xe1" + struct.pack(">H", len(app1_payload) + 2) + app1_payload + b"\xff\xd9"
    )
    photo = tmp_path / "portrait.jpg"
    photo.write_bytes(jpeg)

    assert read_jpeg_exif_orientation(photo) == 8

    cmds: list[list[str]] = []

    def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        if cmd[0] == "ffprobe":
            return _ok_proc(json.dumps({"format": {}, "streams": [{"codec_type": "video"}]}))
        Path(cmd[-1]).write_bytes(b"png")
        return _ok_proc()

    out = tmp_path / "out.png"
    prepare_face_photo(photo, out, runner=fake_runner)
    ffmpeg_cmd = next(c for c in cmds if c[0] == "ffmpeg")
    vf = ffmpeg_cmd[ffmpeg_cmd.index("-vf") + 1]
    assert vf.startswith("transpose=2,scale=")
