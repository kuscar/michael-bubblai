"""Dynamic audio analysis, voice profile selection, and per-song auto-tuning."""

from __future__ import annotations

import array
import math
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from michael_bubblai.state import StateStore, VoiceProfile

_NAMED_VOL_RE = re.compile(
    r"\[(?:Parsed_)?volumedetect@(full|lm|pr)[^\]]*\][^\n]*mean_volume:\s*([-+]?\d+(?:\.\d+)?)\s*dB"
)


class AudioMetrics(BaseModel):
    """Acoustic summary measured from a WAV stem or voice clip."""

    rms_db: float
    active_rms_db: float
    active_ratio: float = Field(ge=0.0, le=1.0)
    peak_db: float
    dynamic_range_db: float = Field(default=0.0, ge=0.0)
    median_f0_hz: float | None = None
    p10_f0_hz: float | None = None
    p90_f0_hz: float | None = None
    low_mid_rel_db: float | None = None
    presence_rel_db: float | None = None


class VocalPresenceEQ(BaseModel):
    """Studio vocal finishing EQ & compression chain tailored to the song mix."""

    highpass_hz: float = Field(default=85.0, ge=20.0, le=200.0)
    mud_cut_db: float = Field(default=0.0, ge=-6.0, le=0.0)
    presence_boost_db: float = Field(default=0.0, ge=0.0, le=7.0)
    air_boost_db: float = Field(default=0.0, ge=0.0, le=4.0)
    compress: bool = True
    makeup_db: float = Field(default=1.5, ge=0.0, le=6.0)

    def to_ffmpeg_filters(self) -> list[str]:
        """Render the EQ & compression chain as FFmpeg audio filter expressions."""
        filters: list[str] = [f"highpass=f={self.highpass_hz:.0f}"]
        if self.mud_cut_db < -0.25:
            filters.append(f"equalizer=f=240:t=q:w=1.2:g={self.mud_cut_db:+.2f}")
        if self.presence_boost_db > 0.25:
            filters.append(f"equalizer=f=2800:t=q:w=1.0:g={self.presence_boost_db:+.2f}")
        if self.air_boost_db > 0.25:
            filters.append(f"treble=g={self.air_boost_db:+.2f}:f=6500")
        if self.compress:
            filters.append(
                f"acompressor=threshold=-18dB:ratio=2.5:attack=12:release=120:"
                f"makeup={self.makeup_db:.1f}dB"
            )
        return filters


class SongAutoTunePlan(BaseModel):
    """Dynamically selected RVC inference and stem-mixing parameters for a song."""

    f0_method: str = "rmvpe"
    pitch_shift: int = Field(default=0, ge=-24, le=24)
    index_rate: float = Field(default=0.90, ge=0.0, le=1.0)
    rms_mix_rate: float = Field(default=0.45, ge=0.0, le=1.0)
    protect: float = Field(default=0.12, ge=0.0, le=0.5)
    lead_gain_db: float = Field(default=2.0, ge=-12.0, le=12.0)
    instrumental_gain_db: float = Field(default=-2.0, ge=-12.0, le=12.0)
    backing_gain_db: float = Field(default=-2.0, ge=-12.0, le=12.0)
    vocal_presence_enhance: bool = True
    summary: str = ""


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _measure_spectral_balance(path: Path) -> tuple[float | None, float | None]:
    """Measure low-mid (150-350 Hz) and vocal presence (1-5 kHz) relative to full-band RMS."""
    if not path.exists() or shutil.which("ffmpeg") is None:
        return None, None
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(path),
            "-t",
            "90",
            "-filter_complex",
            (
                "[0:a]asplit=3[full][lm][pr];"
                "[full]volumedetect@full[o0];"
                "[lm]bandpass=f=240:width_type=h:w=200,volumedetect@lm[o1];"
                "[pr]bandpass=f=2800:width_type=h:w=3600,volumedetect@pr[o2]"
            ),
            "-map",
            "[o0]",
            "-f",
            "null",
            "-",
            "-map",
            "[o1]",
            "-f",
            "null",
            "-",
            "-map",
            "[o2]",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None, None
    parsed = {tag: float(val) for tag, val in _NAMED_VOL_RE.findall(proc.stderr or "")}
    if not {"full", "lm", "pr"}.issubset(parsed):
        return None, None
    full_db, low_mid_db, presence_db = parsed["full"], parsed["lm"], parsed["pr"]
    if full_db <= -75.0:
        return None, None
    return round(low_mid_db - full_db, 2), round(presence_db - full_db, 2)


def _estimate_f0_stats(
    samples: list[float],
    sample_rate: int,
    *,
    fmin: float = 65.0,
    fmax: float = 520.0,
    max_frames: int = 260,
) -> tuple[float | None, float | None, float | None]:
    """Estimate voiced pitch percentiles (p10, median, p90) via normalized autocorrelation."""
    win = int(sample_rate * 0.036)
    if win < 32 or len(samples) < win:
        return None, None, None
    min_lag = max(4, int(sample_rate / fmax))
    max_lag = min(win - 2, int(sample_rate / fmin))
    if max_lag <= min_lag:
        return None, None, None

    total_possible = max(1, (len(samples) - win) // max(1, int(sample_rate * 0.05)))
    stride_frames = max(1, total_possible // max_frames)
    hop = max(1, int(sample_rate * 0.05) * stride_frames)

    f0s: list[float] = []
    for start in range(0, len(samples) - win, hop):
        frame = samples[start : start + win]
        energy = sum(v * v for v in frame) / win
        if energy < 0.00025:
            continue
        mean_val = sum(frame) / win
        centered = [v - mean_val for v in frame]
        r0 = sum(v * v for v in centered)
        if r0 <= 1e-9:
            continue

        best_lag = 0
        best_corr = 0.0
        for lag in range(min_lag, max_lag + 1):
            limit = win - lag
            dot = 0.0
            for i in range(limit):
                dot += centered[i] * centered[i + lag]
            corr = dot / r0
            if corr > best_corr:
                best_corr = corr
                best_lag = lag

        if best_corr >= 0.55 and best_lag > 0:
            f0s.append(sample_rate / best_lag)

    if len(f0s) < 5:
        return None, None, None
    f0s.sort()
    return (
        round(_percentile(f0s, 10.0), 1),
        round(_percentile(f0s, 50.0), 1),
        round(_percentile(f0s, 90.0), 1),
    )


def analyze_wav_metrics(
    path: Path,
    *,
    max_seconds: float = 90.0,
    measure_pitch: bool = True,
    measure_spectrum: bool = True,
) -> AudioMetrics | None:
    """Analyze loudness, activity, pitch distribution, and spectral balance of a PCM WAV file.

    Returns None gracefully if `path` does not exist or is not a valid 16-bit PCM WAV file.
    """
    if not path.exists():
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            n_frames = wf.getnframes()
            if sw != 2 or sr <= 0 or nch <= 0 or n_frames <= 0:
                return None
            read_frames = min(n_frames, int(max_seconds * sr))
            raw_bytes = wf.readframes(read_frames)
    except (wave.Error, OSError, EOFError):
        return None

    pcm = array.array("h")
    pcm.frombytes(raw_bytes)
    if not pcm:
        return None

    # Decimate cleanly to ~8 kHz mono for fast pure-Python energy & F0 measurements.
    decim = max(1, sr // 8000)
    eff_sr = sr // decim
    inv_scale = 1.0 / 32768.0
    if nch == 1:
        mono = [v * inv_scale for v in pcm[::decim]]
    else:
        stride = decim * nch
        left = pcm[0::stride]
        right = pcm[1::stride]
        count = min(len(left), len(right))
        mono = [0.5 * (left[i] + right[i]) * inv_scale for i in range(count)]

    if not mono:
        return None

    peak = max(abs(v) for v in mono)
    peak_db = 20.0 * math.log10(peak + 1e-9)
    total_ms = sum(v * v for v in mono) / len(mono)
    rms_db = 20.0 * math.log10(math.sqrt(total_ms) + 1e-9)

    win = max(1, int(eff_sr * 0.1))
    n_win = len(mono) // win
    active_sq: list[float] = []
    active_dbs: list[float] = []
    for idx in range(n_win):
        seg = mono[idx * win : (idx + 1) * win]
        ms = sum(v * v for v in seg) / win
        db = 20.0 * math.log10(math.sqrt(ms) + 1e-9)
        if db > -40.0:
            active_sq.append(ms)
            active_dbs.append(db)

    active_ratio = (len(active_sq) / n_win) if n_win > 0 else 0.0
    if active_sq:
        active_rms_db = 20.0 * math.log10(math.sqrt(sum(active_sq) / len(active_sq)) + 1e-9)
        active_dbs.sort()
        dynamic_range_db = max(0.0, _percentile(active_dbs, 90.0) - _percentile(active_dbs, 25.0))
    else:
        active_rms_db = rms_db
        dynamic_range_db = 0.0

    p10_f0: float | None = None
    med_f0: float | None = None
    p90_f0: float | None = None
    if measure_pitch and active_ratio > 0.02:
        p10_f0, med_f0, p90_f0 = _estimate_f0_stats(mono, eff_sr)

    low_mid_rel: float | None = None
    presence_rel: float | None = None
    if measure_spectrum and active_ratio > 0.02:
        low_mid_rel, presence_rel = _measure_spectral_balance(path)

    return AudioMetrics(
        rms_db=round(rms_db, 2),
        active_rms_db=round(active_rms_db, 2),
        active_ratio=round(active_ratio, 3),
        peak_db=round(peak_db, 2),
        dynamic_range_db=round(dynamic_range_db, 2),
        median_f0_hz=med_f0,
        p10_f0_hz=p10_f0,
        p90_f0_hz=p90_f0,
        low_mid_rel_db=low_mid_rel,
        presence_rel_db=presence_rel,
    )


def analyze_voice_profile_clips(
    raw_dir: Path,
    *,
    max_clips: int = 3,
    max_seconds_per_clip: float = 45.0,
) -> AudioMetrics | None:
    """Summarize pitch and spectral profile from a voice profile's prepared WAV clips."""
    if not raw_dir.exists():
        return None
    wavs = sorted(raw_dir.glob("*.wav"))[:max_clips]
    if not wavs:
        return None

    measured = [
        m
        for p in wavs
        if (m := analyze_wav_metrics(p, max_seconds=max_seconds_per_clip)) is not None
    ]
    if not measured:
        return None

    def _avg(values: list[float | None]) -> float | None:
        present = [v for v in values if v is not None]
        return round(sum(present) / len(present), 2) if present else None

    return AudioMetrics(
        rms_db=round(sum(m.rms_db for m in measured) / len(measured), 2),
        active_rms_db=round(sum(m.active_rms_db for m in measured) / len(measured), 2),
        active_ratio=round(sum(m.active_ratio for m in measured) / len(measured), 3),
        peak_db=round(max(m.peak_db for m in measured), 2),
        dynamic_range_db=round(sum(m.dynamic_range_db for m in measured) / len(measured), 2),
        median_f0_hz=_avg([m.median_f0_hz for m in measured]),
        p10_f0_hz=_avg([m.p10_f0_hz for m in measured]),
        p90_f0_hz=_avg([m.p90_f0_hz for m in measured]),
        low_mid_rel_db=_avg([m.low_mid_rel_db for m in measured]),
        presence_rel_db=_avg([m.presence_rel_db for m in measured]),
    )


def list_ready_voice_profiles(store: StateStore) -> list[VoiceProfile]:
    """Return all trained voice profiles whose `.pth` and `.index` artifacts exist on disk."""
    from michael_bubblai.state import VoiceStatus

    ready: list[VoiceProfile] = []
    for profile in store.list_voices():
        if profile.status != VoiceStatus.READY or not profile.model_pth or not profile.model_index:
            continue
        if Path(profile.model_pth).exists() and Path(profile.model_index).exists():
            ready.append(profile)
    return ready


def ensure_voice_acoustic_profile(profile: VoiceProfile, store: StateStore) -> AudioMetrics | None:
    """Return cached acoustic metrics for `profile`, computing and saving them on first use."""
    if profile.median_f0_hz is not None:
        return AudioMetrics(
            rms_db=profile.active_rms_db or -25.0,
            active_rms_db=profile.active_rms_db or -25.0,
            active_ratio=0.6,
            peak_db=-3.0,
            median_f0_hz=profile.median_f0_hz,
            p10_f0_hz=profile.p10_f0_hz,
            p90_f0_hz=profile.p90_f0_hz,
            low_mid_rel_db=profile.low_mid_rel_db,
            presence_rel_db=profile.presence_rel_db,
        )

    raw_dir = store.paths.voice_raw_dir(profile.voice_id)
    metrics = analyze_voice_profile_clips(raw_dir)
    if metrics is not None:
        profile.median_f0_hz = metrics.median_f0_hz
        profile.p10_f0_hz = metrics.p10_f0_hz
        profile.p90_f0_hz = metrics.p90_f0_hz
        profile.active_rms_db = metrics.active_rms_db
        profile.low_mid_rel_db = metrics.low_mid_rel_db
        profile.presence_rel_db = metrics.presence_rel_db
        store.save_voice(profile)
    return metrics


def select_best_voice_profile(
    candidates: list[VoiceProfile],
    song_lead_metrics: AudioMetrics | None,
    *,
    store: StateStore,
) -> VoiceProfile:
    """Pick the trained voice profile that best fits the song's vocal pitch & timbre."""
    if not candidates:
        raise ValueError("No trained voice profiles are available. Train a voice profile first.")
    if len(candidates) == 1:
        return candidates[0]

    song_f0 = song_lead_metrics.median_f0_hz if song_lead_metrics else None
    song_presence = song_lead_metrics.presence_rel_db if song_lead_metrics else None

    def _score(profile: VoiceProfile) -> tuple[float, float, int]:
        voice_metrics = ensure_voice_acoustic_profile(profile, store)
        pitch_penalty = 6.0
        if song_f0 and voice_metrics and voice_metrics.median_f0_hz:
            semitone_diff = abs(12.0 * math.log2(song_f0 / voice_metrics.median_f0_hz))
            # Prefer close natural pitch match; allow octave shift as secondary option.
            pitch_penalty = min(semitone_diff, abs(semitone_diff - 12.0) + 3.0)

        presence_penalty = 0.0
        if (
            song_presence is not None
            and voice_metrics
            and voice_metrics.presence_rel_db is not None
        ):
            presence_penalty = max(0.0, song_presence - voice_metrics.presence_rel_db) * 0.15

        # Lower score is better; break ties by training duration & epochs (negated).
        return (
            pitch_penalty + presence_penalty,
            -profile.total_duration_seconds,
            -profile.epochs_trained,
        )

    return min(candidates, key=_score)


def plan_song_autotune(
    lead_metrics: AudioMetrics | None,
    instrumental_metrics: AudioMetrics | None,
    backing_metrics: AudioMetrics | None,
    voice_metrics: AudioMetrics | None,
    *,
    base_f0_method: str = "rmvpe",
) -> SongAutoTunePlan:
    """Choose optimal per-song RVC + mix parameters maximizing likeness to the user's voice.

    Priorities:
    1. Stay 100% in key with the music (pitch_shift is only 0 or a full octave +/-12).
    2. Keep strong user speaker likeness (high index_rate, low protect so the user's voice
       replaces the original singer rather than blending back toward the artist).
    3. Make the user's voice clearly audible and punchy over dense instrumentals & choirs
       via dynamic volume-envelope tracking and stem gain balancing.
    """
    notes: list[str] = []

    # 1. Pitch shift: stay in key (0), shifting a full octave only for true octave mismatches.
    pitch_shift = 0
    semitone_gap = 0.0
    if lead_metrics and lead_metrics.median_f0_hz and voice_metrics and voice_metrics.median_f0_hz:
        ratio = lead_metrics.median_f0_hz / voice_metrics.median_f0_hz
        semitone_gap = abs(12.0 * math.log2(ratio))
        if ratio >= 1.65:
            pitch_shift = -12
            semitone_gap = abs(12.0 * math.log2(ratio / 2.0))
            notes.append(f"octave-down ({lead_metrics.median_f0_hz:.0f}Hz -> user)")
        elif ratio <= 0.60:
            pitch_shift = 12
            semitone_gap = abs(12.0 * math.log2(ratio * 2.0))
            notes.append(f"octave-up ({lead_metrics.median_f0_hz:.0f}Hz -> user)")

    # 2. Index rate: keep high (0.86-0.95) for strong user-voice likeness, easing gently
    # only if the melody pushes well outside the user's natural comfort range.
    if semitone_gap >= 5.0:
        index_rate = 0.86
    elif semitone_gap >= 3.0:
        index_rate = 0.90
    else:
        index_rate = 0.94

    # 3. Analyze mix density (instrumental loudness + backing choir activity/loudness).
    inst_active = instrumental_metrics.active_rms_db if instrumental_metrics else -19.0
    lead_active = lead_metrics.active_rms_db if lead_metrics else -18.5
    lead_dyn = lead_metrics.dynamic_range_db if lead_metrics else 6.0

    backing_active_ratio = backing_metrics.active_ratio if backing_metrics else 0.0
    backing_active_db = backing_metrics.active_rms_db if backing_metrics else -60.0
    backing_prominence = (
        (backing_active_db - lead_active) if backing_active_ratio >= 0.12 else -30.0
    )

    is_hot_mix = inst_active > -18.0
    has_loud_choir = backing_active_ratio >= 0.25 and backing_prominence > -11.0

    # 4. Volume envelope (rms_mix_rate): lower follows source punchy chorus dynamics without
    # changing vocal identity (0 = 100% source loudness contour, 1 = 100% model contour).
    if is_hot_mix or has_loud_choir or lead_dyn >= 8.5:
        rms_mix_rate = 0.35
        notes.append("dynamic-punch envelope")
    elif inst_active > -21.0:
        rms_mix_rate = 0.45
    else:
        rms_mix_rate = 0.60
        notes.append("smooth-ballad envelope")

    # 5. Protect: keep low (0.08-0.16) so the user's voice dominates instead of the artist's,
    # while preserving consonant intelligibility on dense mixes.
    if is_hot_mix and has_loud_choir:
        protect = 0.15
    elif is_hot_mix or has_loud_choir:
        protect = 0.12
    else:
        protect = 0.08

    # 6. Dynamic stem mix gains (paired with lossless mono->stereo & presence EQ in mix_stems).
    if is_hot_mix:
        inst_gain = round(_clamp(-1.5 - (inst_active + 18.0) * 0.45, -3.5, -1.5), 1)
    else:
        inst_gain = -1.5

    if has_loud_choir:
        # Duck dense/loud chorus choirs so they support the user's voice rather than bury it.
        choir_excess = _clamp((backing_active_ratio - 0.20) * 5.0, 0.0, 2.5)
        backing_gain = round(_clamp(-3.0 - choir_excess, -6.0, -3.0), 1)
        notes.append(f"ducked loud backing ({backing_gain:+.1f}dB)")
    elif backing_active_ratio >= 0.12:
        backing_gain = -1.5
    else:
        backing_gain = 0.0

    lead_gain = 2.0
    if is_hot_mix:
        lead_gain += 0.5
    if has_loud_choir:
        lead_gain += 1.0
    lead_gain = round(_clamp(lead_gain, 1.5, 4.0), 1)

    summary = (
        f"f0={base_f0_method}, pitch={pitch_shift:+d}, index={index_rate:.2f}, "
        f"env={rms_mix_rate:.2f}, protect={protect:.2f}, "
        f"gains(lead={lead_gain:+.1f}, inst={inst_gain:+.1f}, back={backing_gain:+.1f} dB)"
    )
    if notes:
        summary = f"{summary} [{', '.join(notes)}]"

    return SongAutoTunePlan(
        f0_method=base_f0_method,
        pitch_shift=pitch_shift,
        index_rate=index_rate,
        rms_mix_rate=rms_mix_rate,
        protect=protect,
        lead_gain_db=lead_gain,
        instrumental_gain_db=inst_gain,
        backing_gain_db=backing_gain,
        vocal_presence_enhance=True,
        summary=summary,
    )


def compute_vocal_presence_eq(
    cloned_metrics: AudioMetrics | None,
    reference_lead_metrics: AudioMetrics | None,
    instrumental_metrics: AudioMetrics | None = None,
) -> VocalPresenceEQ:
    """Compute a tailored vocal EQ & compression chain so the user's voice cuts through the mix.

    Compares the converted vocal's spectral balance (150-350 Hz low-mid vs 1-5 kHz presence)
    against the original studio lead vocal and instrumental, compensating for dark/dry
    training recordings without altering vocal identity.
    """
    if (
        cloned_metrics is None
        or reference_lead_metrics is None
        or cloned_metrics.presence_rel_db is None
        or reference_lead_metrics.presence_rel_db is None
    ):
        return VocalPresenceEQ(
            highpass_hz=85.0,
            mud_cut_db=-1.5,
            presence_boost_db=2.5,
            air_boost_db=1.0,
            compress=True,
            makeup_db=1.5,
        )

    presence_gap = reference_lead_metrics.presence_rel_db - cloned_metrics.presence_rel_db
    # Boost 2.8 kHz presence proportionally when the cloned voice is darker than the studio lead.
    presence_boost = round(_clamp(presence_gap * 0.45, 0.5, 6.0), 2)
    air_boost = round(_clamp((presence_gap - 3.5) * 0.25, 0.0, 2.5), 2)

    mud_cut = 0.0
    if (
        cloned_metrics.low_mid_rel_db is not None
        and reference_lead_metrics.low_mid_rel_db is not None
    ):
        mud_excess = cloned_metrics.low_mid_rel_db - reference_lead_metrics.low_mid_rel_db
        if mud_excess > 0.5:
            mud_cut = round(-_clamp(mud_excess * 0.7, 0.0, 3.5), 2)

    # Extra gentle compression makeup when the instrumental is loud/heavily mastered.
    makeup = 2.0 if (instrumental_metrics and instrumental_metrics.active_rms_db > -17.5) else 1.5

    return VocalPresenceEQ(
        highpass_hz=85.0,
        mud_cut_db=mud_cut,
        presence_boost_db=presence_boost,
        air_boost_db=air_boost,
        compress=True,
        makeup_db=makeup,
    )
