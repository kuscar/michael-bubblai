"""Tests for dynamic audio analysis, auto voice selection, and per-song auto-tuning."""

from __future__ import annotations

import array
import math
import wave
from pathlib import Path

from michael_bubblai.autotune import (
    AudioMetrics,
    analyze_wav_metrics,
    compute_vocal_presence_eq,
    plan_song_autotune,
    select_best_voice_profile,
)
from michael_bubblai.config import StoragePaths
from michael_bubblai.state import StateStore, VoiceProfile, VoiceStatus


def _write_sine_wav(
    path: Path,
    *,
    freq_hz: float = 200.0,
    duration_s: float = 1.5,
    sample_rate: int = 16000,
    amplitude: float = 0.25,
    channels: int = 1,
) -> Path:
    n = int(sample_rate * duration_s)
    samples = array.array("h")
    for i in range(n):
        val = int(amplitude * 32767 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
        for _ in range(channels):
            samples.append(val)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return path


def test_analyze_wav_metrics_measures_pitch_and_loudness(tmp_path: Path) -> None:
    wav = _write_sine_wav(tmp_path / "tone.wav", freq_hz=200.0, amplitude=0.25)
    metrics = analyze_wav_metrics(wav, measure_pitch=True, measure_spectrum=False)
    assert metrics is not None
    assert metrics.active_ratio > 0.9
    assert -16.0 <= metrics.active_rms_db <= -14.0
    assert metrics.median_f0_hz is not None
    assert 190.0 <= metrics.median_f0_hz <= 210.0


def test_analyze_wav_metrics_returns_none_for_invalid_bytes(tmp_path: Path) -> None:
    fake = tmp_path / "fake.wav"
    fake.write_bytes(b"not-a-wav")
    assert analyze_wav_metrics(fake) is None


def test_plan_song_autotune_ducks_loud_choir_and_keeps_strong_user_likeness() -> None:
    # Modeled directly after Bruno Racki's "Za Bozic" measurements:
    # hot pop mix (-16.5 dB inst), loud chorus choir (56% active), high chorus (224 Hz)
    lead = AudioMetrics(
        rms_db=-19.1,
        active_rms_db=-18.0,
        active_ratio=0.75,
        peak_db=-2.3,
        dynamic_range_db=9.0,
        median_f0_hz=224.0,
    )
    inst = AudioMetrics(
        rms_db=-16.2,
        active_rms_db=-16.5,
        active_ratio=0.96,
        peak_db=-0.9,
        dynamic_range_db=5.0,
    )
    backing = AudioMetrics(
        rms_db=-23.4,
        active_rms_db=-24.9,
        active_ratio=0.56,
        peak_db=-0.9,
        dynamic_range_db=7.0,
    )
    user_voice = AudioMetrics(
        rms_db=-26.5,
        active_rms_db=-24.0,
        active_ratio=0.58,
        peak_db=-5.0,
        median_f0_hz=175.0,
    )

    plan = plan_song_autotune(lead, inst, backing, user_voice)
    assert plan.pitch_shift == 0  # never shift out of key
    assert plan.index_rate >= 0.85  # stays strongly in the user's voice
    assert plan.protect <= 0.16  # keeps original artist consonants from bleeding through
    assert plan.rms_mix_rate <= 0.40  # tracks punchy chorus loudness contour
    assert plan.backing_gain_db <= -4.0  # ducks the loud chorus choir
    assert plan.instrumental_gain_db <= -2.0  # makes room in the hot instrumental
    assert plan.lead_gain_db >= 3.0  # lifts user's lead vocal upfront


def test_plan_song_autotune_uses_octave_shift_only_for_true_octave_gap() -> None:
    soprano = AudioMetrics(
        rms_db=-18.0, active_rms_db=-17.0, active_ratio=0.7, peak_db=-2.0, median_f0_hz=360.0
    )
    baritone_user = AudioMetrics(
        rms_db=-24.0, active_rms_db=-22.0, active_ratio=0.6, peak_db=-4.0, median_f0_hz=150.0
    )
    plan = plan_song_autotune(soprano, None, None, baritone_user)
    assert plan.pitch_shift == -12


def test_compute_vocal_presence_eq_boosts_dark_cloned_vocal() -> None:
    cloned = AudioMetrics(
        rms_db=-22.9,
        active_rms_db=-21.4,
        active_ratio=0.71,
        peak_db=-7.8,
        low_mid_rel_db=-2.8,
        presence_rel_db=-25.9,
    )
    orig_lead = AudioMetrics(
        rms_db=-19.1,
        active_rms_db=-18.0,
        active_ratio=0.75,
        peak_db=-2.3,
        low_mid_rel_db=-6.7,
        presence_rel_db=-11.5,
    )
    inst = AudioMetrics(rms_db=-16.2, active_rms_db=-16.5, active_ratio=0.96, peak_db=-0.9)

    eq = compute_vocal_presence_eq(cloned, orig_lead, inst)
    assert eq.mud_cut_db <= -2.0
    assert eq.presence_boost_db >= 5.0
    assert eq.air_boost_db >= 2.0
    filters = ",".join(eq.to_ffmpeg_filters())
    assert "highpass=f=85" in filters
    assert "equalizer=f=2800" in filters
    assert "acompressor=" in filters


def test_select_best_voice_profile_picks_closest_pitch_match(tmp_path: Path) -> None:
    store = StateStore(StoragePaths(tmp_path))

    def _make_voice(vid: str, f0: float) -> VoiceProfile:
        model_dir = store.paths.voice_model_dir(vid)
        model_dir.mkdir(parents=True, exist_ok=True)
        pth = model_dir / f"{vid}.pth"
        idx = model_dir / f"{vid}.index"
        pth.write_bytes(b"pth")
        idx.write_bytes(b"idx")
        prof = VoiceProfile(
            voice_id=vid,
            display_name=vid,
            status=VoiceStatus.READY,
            model_pth=str(pth),
            model_index=str(idx),
            median_f0_hz=f0,
            epochs_trained=250,
            total_duration_seconds=600.0,
        )
        return store.save_voice(prof)

    deep_voice = _make_voice("deep_baritone", 125.0)
    bright_voice = _make_voice("bright_tenor", 220.0)

    song = AudioMetrics(
        rms_db=-18.0, active_rms_db=-17.0, active_ratio=0.7, peak_db=-2.0, median_f0_hz=230.0
    )
    chosen = select_best_voice_profile([deep_voice, bright_voice], song, store=store)
    assert chosen.voice_id == "bright_tenor"
