"""Dependency-light beat, tempo, and bar-grid analysis for uploaded audio.

This is intentionally a pragmatic frontend aid rather than another learned
model.  It derives an onset-strength envelope, estimates pulse periodicity by
autocorrelation, tracks the beat phase, and uses beat accents to infer a basic
meter.  Low-confidence/silent inputs degrade to a neutral 120 BPM grid while
making that uncertainty explicit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from muscriptor.utils.midi import (
    MAX_MIDI_TIME_SECONDS,
    validate_tempo_bpm,
    validate_time_signature,
)


_ENVELOPE_RATE = 100.0
_MAX_ANALYSIS_SECONDS = 10 * 60.0
_MAX_RETURNED_BEATS = 20_000
_DEFAULT_BPM = 120.0
_LOW_CONFIDENCE_OCTAVE_THRESHOLD = 0.5
_COMPOUND_METER_CONFIDENCE_THRESHOLD = 0.25


@dataclass(frozen=True)
class _MeterResult:
    signature: tuple[int, int]
    phase: int
    confidence: float
    pulse_count: int


def _choose_octave_adjustment(
    raw_pulse_bpm: float,
    confidence: float,
    meter: _MeterResult,
) -> float:
    """Choose a conservative pulse-to-tempo octave normalization.

    Pulse trackers commonly lock onto eighth-note subdivisions. Clear inferred
    denominator-8 meters already perform that pulse-to-quarter conversion, so
    they must not be halved again. Otherwise pulses above 200 BPM default to
    their half-tempo interpretation; 180--200 BPM is halved only when the
    periodicity estimate itself is uncertain.
    """
    confident_eighth_meter = (
        meter.signature[1] == 8
        and meter.pulse_count == meter.signature[0]
        and meter.confidence >= _COMPOUND_METER_CONFIDENCE_THRESHOLD
    )
    if confident_eighth_meter:
        return 1.0
    if raw_pulse_bpm > 200.0:
        return 0.5
    if raw_pulse_bpm >= 180.0 and confidence < _LOW_CONFIDENCE_OCTAVE_THRESHOLD:
        return 0.5
    return 1.0


def _mono_numpy(waveform: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(waveform, torch.Tensor):
        array = waveform.detach().float().cpu().numpy()
    else:
        array = np.asarray(waveform, dtype=np.float32)
    if array.ndim == 0:
        raise ValueError("waveform must have at least one dimension")
    if array.size == 0 or array.shape[-1] == 0:
        return np.zeros(0, dtype=np.float32)
    if array.ndim > 1:
        array = array.reshape((-1, array.shape[-1])).mean(axis=0)
    return np.nan_to_num(array.astype(np.float32, copy=False), copy=False)


def _window_mean(values: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    cumulative = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    ends = np.minimum(starts + length, len(values))
    counts = np.maximum(1, ends - starts)
    return (cumulative[ends] - cumulative[starts]) / counts


def _onset_envelope(
    audio: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, float, bool]:
    """Return a 100 Hz onset-strength envelope and a silence flag."""
    analysis_samples = min(len(audio), round(_MAX_ANALYSIS_SECONDS * sample_rate))
    audio = audio[:analysis_samples]
    if len(audio) == 0:
        return np.zeros(1, dtype=np.float64), _ENVELOPE_RATE, True
    # Timing needs millisecond-scale energy changes, not full-bandwidth audio.
    # Decimating before allocating float64 work arrays keeps a ten-minute
    # 48-kHz upload well below the hundreds-of-megabytes range.
    decimation = max(1, math.ceil(sample_rate / 8_000))
    if decimation > 1:
        audio = audio[::decimation]
    analysis_rate = sample_rate / decimation
    audio = audio.astype(np.float64, copy=False)
    audio -= np.mean(audio)
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio * audio)))
    silent = peak < 1e-4 or rms < 1e-5

    hop = max(1, round(analysis_rate / _ENVELOPE_RATE))
    frame = max(hop, round(0.04 * analysis_rate))
    starts = np.arange(0, len(audio), hop, dtype=np.int64)
    energy = np.sqrt(np.maximum(_window_mean(audio * audio, starts, frame), 0.0))
    # A high-frequency/attack proxy helps with equal-amplitude click trains and
    # drums whose broad RMS changes are brief.
    difference = np.abs(np.diff(audio, prepend=audio[0]))
    attack = _window_mean(difference, starts, frame)

    log_energy = np.log1p(100.0 * energy)
    log_attack = np.log1p(100.0 * attack)
    novelty = np.maximum(0.0, np.diff(log_energy, prepend=0.0))
    novelty += 0.5 * np.maximum(0.0, np.diff(log_attack, prepend=0.0))
    if len(novelty) >= 3:
        novelty = np.convolve(novelty, np.array([0.25, 0.5, 0.25]), mode="same")
    positive_novelty = novelty[novelty > 1e-12]
    # Sparse click tracks can occupy far below five percent of frames; taking
    # a percentile over all frames would therefore call a perfectly rhythmic
    # signal silent merely because most novelty samples are zero.
    scale = float(np.percentile(positive_novelty, 90)) if len(positive_novelty) else 0.0
    if scale > 1e-10:
        novelty = np.clip(novelty / scale, 0.0, 4.0)
    else:
        novelty = np.zeros_like(novelty)
        silent = True
    return novelty, analysis_rate / hop, silent


def _estimate_bpm(
    novelty: np.ndarray,
    envelope_rate: float,
    silent: bool,
) -> tuple[float, float]:
    if silent or len(novelty) < 8 or float(np.max(novelty)) <= 1e-8:
        return _DEFAULT_BPM, 0.0
    centered = novelty - np.mean(novelty)
    fft_size = 1 << (2 * len(centered) - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=fft_size)
    autocorrelation = np.fft.irfft(spectrum * np.conjugate(spectrum), n=fft_size)
    autocorrelation = autocorrelation[: len(centered)]
    zero = max(float(autocorrelation[0]), 1e-12)
    autocorrelation /= zero

    minimum_lag = max(1, math.floor(envelope_rate * 60.0 / 300.0))
    maximum_lag = min(
        len(autocorrelation) - 1,
        math.ceil(envelope_rate * 60.0 / 30.0),
    )
    if maximum_lag <= minimum_lag:
        return _DEFAULT_BPM, 0.0

    # A stable onset-to-onset interval is more precise than an integer-lag ACF
    # when the real period is fractional (e.g. 90 BPM at a 100-Hz envelope is
    # 66.667 frames). Integer ACF can make every third click align perfectly
    # and otherwise misreport 30 BPM. Use the direct interval only when its
    # robust dispersion says the peaks really form a regular train.
    peak_threshold = max(
        1e-8,
        0.1 * float(np.max(novelty)),
        float(np.percentile(novelty[novelty > 1e-8], 40)),
    )
    peak_mask = np.zeros(len(novelty), dtype=bool)
    if len(novelty) >= 3:
        peak_mask[1:-1] = (novelty[1:-1] >= novelty[:-2]) & (
            novelty[1:-1] > novelty[2:]
        )
    raw_peaks = np.flatnonzero(peak_mask & (novelty >= peak_threshold))
    peaks: list[int] = []
    minimum_separation = max(1, minimum_lag // 2)
    for candidate in raw_peaks:
        if not peaks or candidate - peaks[-1] >= minimum_separation:
            peaks.append(int(candidate))
        elif novelty[candidate] > novelty[peaks[-1]]:
            peaks[-1] = int(candidate)
    if len(peaks) >= 4:
        intervals = np.diff(np.asarray(peaks, dtype=np.float64))
        intervals = intervals[(intervals >= minimum_lag) & (intervals <= maximum_lag)]
        if len(intervals) >= 3:
            period = float(np.median(intervals))
            dispersion = float(
                np.median(np.abs(intervals - period)) / max(period, 1e-12)
            )
            direct_bpm = 60.0 * envelope_rate / period
            if dispersion <= 0.2 and 30.0 <= direct_bpm <= 300.0:
                confidence = np.clip(
                    0.7 + 0.2 * min(1.0, len(intervals) / 12.0) - 0.5 * dispersion,
                    0.0,
                    0.95,
                )
                return round(float(direct_bpm), 3), round(float(confidence), 4)

    lags = np.arange(minimum_lag, maximum_lag + 1)
    scores = np.maximum(0.0, autocorrelation[lags]).copy()
    twice = lags * 2
    valid_twice = twice < len(autocorrelation)
    scores[valid_twice] += 0.2 * np.maximum(0.0, autocorrelation[twice[valid_twice]])
    three_times = lags * 3
    valid_three = three_times < len(autocorrelation)
    scores[valid_three] += 0.1 * np.maximum(
        0.0, autocorrelation[three_times[valid_three]]
    )
    # A lag at two or three times the actual pulse is also a strong ACF peak.
    # Penalize it when a shorter divisor already explains the rhythm; this is
    # the classic half/third-tempo ambiguity in click tracks and drum loops.
    half = np.maximum(1, np.rint(lags / 2).astype(int))
    third = np.maximum(1, np.rint(lags / 3).astype(int))
    scores -= 0.55 * np.maximum(0.0, autocorrelation[half])
    scores -= 0.4 * np.maximum(0.0, autocorrelation[third])
    # Prefer the earliest (highest-tempo) local peak that is nearly as strong
    # as the best comb score. A half-period candidate has little direct ACF
    # energy and does not pass this threshold, while 2x/3x-lag subharmonics do
    # not steal the result from the fundamental pulse.
    local_peak = np.ones(len(scores), dtype=bool)
    if len(scores) > 2:
        local_peak[1:-1] = (scores[1:-1] >= scores[:-2]) & (scores[1:-1] >= scores[2:])
    best_score = float(np.max(scores))
    eligible = np.flatnonzero(local_peak & (scores >= 0.85 * best_score))
    best_position = int(eligible[0] if len(eligible) else np.argmax(scores))
    best_lag = float(lags[best_position])

    # Sub-frame parabolic interpolation noticeably improves stable click-track
    # estimates without adding a signal-processing dependency.
    if 0 < best_position < len(scores) - 1:
        left, center, right = scores[best_position - 1 : best_position + 2]
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-12:
            best_lag += float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
    bpm = float(np.clip(60.0 * envelope_rate / best_lag, 30.0, 300.0))

    periodicity = float(np.clip(autocorrelation[round(best_lag)], 0.0, 1.0))
    peak = float(scores[best_position])
    median = float(np.median(scores))
    prominence = float(np.clip((peak - median) / (abs(peak) + 1e-12), 0.0, 1.0))
    competitor_scores: list[float] = []
    for competing_lag in (best_lag / 2.0, best_lag * 2.0):
        position = round(competing_lag) - minimum_lag
        if 0 <= position < len(scores):
            competitor_scores.append(float(scores[position]))
    competitor = max(competitor_scores, default=0.0)
    octave_margin = float(np.clip((peak - competitor) / (abs(peak) + 1e-12), 0.0, 1.0))
    confidence = float(
        np.clip(
            (0.6 * periodicity + 0.4 * prominence) * (0.5 + 0.5 * octave_margin),
            0.0,
            1.0,
        )
    )
    return round(bpm, 3), round(confidence, 4)


def _phase_score(novelty: np.ndarray, period: float, phase: int) -> float:
    positions = np.rint(phase + np.arange(0, len(novelty) / period) * period).astype(
        int
    )
    positions = positions[(positions >= 0) & (positions < len(novelty))]
    if len(positions) == 0:
        return 0.0
    return float(np.sum(novelty[positions]) / math.sqrt(len(positions)))


def _novelty_peak_indices(novelty: np.ndarray, minimum_separation: int) -> list[int]:
    if len(novelty) < 3 or float(np.max(novelty)) <= 1e-8:
        return []
    positive = novelty[novelty > 1e-8]
    threshold = max(
        1e-8,
        0.1 * float(np.max(novelty)),
        float(np.percentile(positive, 40)),
    )
    mask = np.zeros(len(novelty), dtype=bool)
    mask[1:-1] = (novelty[1:-1] >= novelty[:-2]) & (novelty[1:-1] > novelty[2:])
    peaks: list[int] = []
    for candidate in np.flatnonzero(mask & (novelty >= threshold)):
        if not peaks or candidate - peaks[-1] >= minimum_separation:
            peaks.append(int(candidate))
        elif novelty[candidate] > novelty[peaks[-1]]:
            peaks[-1] = int(candidate)
    return peaks


def _track_beats(
    novelty: np.ndarray,
    envelope_rate: float,
    bpm: float,
    duration: float,
) -> tuple[list[float], list[float]]:
    period = envelope_rate * 60.0 / bpm
    has_onsets = len(novelty) > 0 and float(np.max(novelty)) > 1e-8
    if has_onsets:
        phases = range(max(1, min(len(novelty), round(period))))
        phase_window = novelty[: min(len(novelty), round(8.0 * envelope_rate))]
        phase = max(
            phases,
            key=lambda candidate: _phase_score(phase_window, period, candidate),
        )
    else:
        phase = 0

    beat_frames: list[float] = [float(phase)]
    strengths: list[float] = [
        float(novelty[phase]) if 0 <= phase < len(novelty) else 0.0
    ]
    current = float(phase)
    current_period = period
    positive = novelty[novelty > 1e-8]
    threshold = (
        max(1e-8, 0.05 * float(np.max(novelty)), float(np.percentile(positive, 20)))
        if len(positive)
        else math.inf
    )
    analysis_end = len(novelty) - 1
    while len(beat_frames) < _MAX_RETURNED_BEATS:
        expected = current + current_period
        if expected / envelope_rate > duration + 1e-9:
            break
        selected = expected
        selected_strength = 0.0
        if has_onsets and expected <= analysis_end:
            radius = max(2, round(0.30 * current_period))
            left = max(0, round(expected) - radius)
            right = min(len(novelty), round(expected) + radius + 1)
            if right > left:
                local = novelty[left:right]
                peak_offset = int(np.argmax(local))
                candidate = float(left + peak_offset)
                candidate_strength = float(local[peak_offset])
                if candidate_strength >= threshold:
                    selected = candidate
                    selected_strength = candidate_strength
                    interval = selected - current
                    if 0.65 * current_period <= interval <= 1.35 * current_period:
                        current_period = 0.8 * current_period + 0.2 * interval
        if selected <= current:
            selected = current + current_period
        beat_frames.append(selected)
        strengths.append(selected_strength)
        current = selected

    beat_times = [round(frame / envelope_rate, 4) for frame in beat_frames]
    # Very short clips can have their best phase just beyond the audio.  A zero
    # anchor is more useful to the editor than returning an empty beat list.
    if not beat_times or beat_times[0] > duration:
        beat_times = [0.0]
        strengths = [0.0]
    return beat_times, strengths[: len(beat_times)]


def _phase_for_meter(strengths: list[float], beats_per_bar: int) -> int:
    if not strengths or beats_per_bar <= 1:
        return 0
    means = []
    for phase in range(beats_per_bar):
        values = strengths[phase::beats_per_bar]
        means.append(float(np.mean(values)) if values else -math.inf)
    return int(np.argmax(means))


def _infer_meter(strengths: list[float]) -> _MeterResult:
    if len(strengths) < 6 or float(np.std(strengths)) < 0.03:
        return _MeterResult((4, 4), 0, 0.0, 4)
    scale = float(np.std(strengths)) + 1e-6
    # Conservative priors keep ambiguous/unaccented material at 4/4. Odd and
    # compound candidates can still win when a stable accent cycle provides
    # real evidence; ``pulse_count`` records the detected accent-cycle unit.
    candidates = [
        ((4, 4), 4, 0.08),
        ((3, 4), 3, 0.04),
        ((2, 4), 2, 0.01),
        ((5, 4), 5, 0.0),
        ((6, 8), 6, -0.02),
        ((7, 8), 7, -0.03),
    ]
    best: tuple[float, tuple[int, int], int] | None = None
    all_scores: list[float] = []
    for signature, beats_per_bar, prior in candidates:
        phase = _phase_for_meter(strengths, beats_per_bar)
        downbeats = strengths[phase::beats_per_bar]
        others = [
            value
            for index, value in enumerate(strengths)
            if index % beats_per_bar != phase
        ]
        separation = (float(np.mean(downbeats)) - float(np.mean(others))) / scale
        cycles = max(1, len(downbeats))
        score = separation * min(1.0, math.sqrt(cycles / 3.0)) + prior
        all_scores.append(score)
        if best is None or score > best[0]:
            best = (score, signature, phase)
    assert best is not None
    if best[0] < 0.15:
        return _MeterResult((4, 4), 0, 0.0, 4)
    runner_up = sorted(all_scores, reverse=True)[1] if len(all_scores) > 1 else 0.0
    confidence = float(np.clip((best[0] - runner_up) / (abs(best[0]) + 1e-6), 0, 1))
    if confidence < 0.15:
        return _MeterResult((4, 4), 0, 0.0, 4)
    if best[1][1] == 8 and confidence < _COMPOUND_METER_CONFIDENCE_THRESHOLD:
        return _MeterResult((4, 4), 0, 0.0, 4)
    pulse_count = next(
        count for signature, count, _prior in candidates if signature == best[1]
    )
    return _MeterResult(best[1], best[2], round(confidence, 4), pulse_count)


def _quarter_beats_per_bar(signature: tuple[int, int]) -> float:
    """Return bar length in canonical MIDI quarter-note beats."""
    return signature[0] * 4.0 / signature[1]


def _downbeats(
    beat_times: list[float],
    strengths: list[float],
    signature: tuple[int, int],
    inferred_pulse_count: int | None = None,
) -> tuple[list[float], float]:
    if inferred_pulse_count is not None:
        phase = _phase_for_meter(strengths, inferred_pulse_count)
        downbeat_times = beat_times[phase::inferred_pulse_count]
        if not downbeat_times:
            downbeat_times = [0.0]
        return downbeat_times, downbeat_times[0]
    count = _quarter_beats_per_bar(signature)
    integer_count = round(count)
    if math.isclose(count, integer_count, abs_tol=1e-9):
        phase = _phase_for_meter(strengths, integer_count)
        downbeat_times = beat_times[phase::integer_count]
    else:
        # Odd meters such as 7/8 land between quarter-grid points every other
        # bar. Interpolate on the absolute-second beat track for UI markers.
        downbeat_times = []
        position = 0.0
        while (
            position <= len(beat_times) - 1
            and len(downbeat_times) < _MAX_RETURNED_BEATS
        ):
            left = math.floor(position)
            fraction = position - left
            if left + 1 < len(beat_times):
                value = beat_times[left] + fraction * (
                    beat_times[left + 1] - beat_times[left]
                )
            else:
                value = beat_times[left]
            downbeat_times.append(round(value, 4))
            position += count
    if not downbeat_times:
        downbeat_times = [0.0]
    return downbeat_times, downbeat_times[0]


def _tempo_map(
    beat_times: list[float],
    bpm: float,
    beats_per_bar: float,
    confidence: float,
) -> list[dict[str, float]]:
    points = [{"time": 0.0, "bpm": round(bpm, 3)}]
    if confidence < 0.1 or len(beat_times) < 8:
        return points
    intervals = np.diff(np.asarray(beat_times, dtype=np.float64))
    valid = (intervals > 60.0 / 400.0) & (intervals < 60.0 / 20.0)
    if not np.any(valid):
        return points
    step = max(2, round(beats_per_bar))
    last_bpm = bpm
    for beat_index in range(step, len(beat_times) - 1, step):
        left = max(0, beat_index - 2)
        right = min(len(intervals), beat_index + 2)
        local = intervals[left:right]
        local = local[(local > 60.0 / 400.0) & (local < 60.0 / 20.0)]
        if len(local) == 0:
            continue
        local_bpm = float(np.clip(60.0 / np.median(local), 20.0, 400.0))
        # Suppress tracker jitter; meaningful rubato/tempo changes still pass.
        if abs(local_bpm - last_bpm) < max(0.75, 0.01 * last_bpm):
            continue
        time = round(float(beat_times[beat_index]), 4)
        if time <= points[-1]["time"]:
            continue
        points.append({"time": time, "bpm": round(local_bpm, 3)})
        last_bpm = local_bpm
        if len(points) >= 512:
            break
    return points


def _tempo_map_from_onsets(
    novelty: np.ndarray,
    envelope_rate: float,
    fallback_bpm: float,
    confidence: float,
) -> list[dict[str, float]] | None:
    """Build a sparse local-tempo map when onset intervals are stable."""
    if confidence < 0.1:
        return None
    minimum_lag = max(1, math.floor(envelope_rate * 60.0 / 300.0))
    maximum_lag = math.ceil(envelope_rate * 60.0 / 30.0)
    peaks = _novelty_peak_indices(novelty, max(1, minimum_lag // 2))
    if len(peaks) < 8:
        return None
    intervals = np.diff(np.asarray(peaks, dtype=np.float64))
    points: list[dict[str, float]] = []
    last_bpm: float | None = None
    for start in range(0, len(intervals), 4):
        local = intervals[start : start + 5]
        local = local[(local >= minimum_lag) & (local <= maximum_lag)]
        if len(local) < 3:
            continue
        period = float(np.median(local))
        dispersion = float(np.median(np.abs(local - period)) / max(period, 1e-12))
        if dispersion > 0.12:
            continue
        bpm = float(np.clip(60.0 * envelope_rate / period, 20.0, 400.0))
        if not 0.5 * fallback_bpm <= bpm <= 2.0 * fallback_bpm:
            continue
        if last_bpm is not None and abs(bpm - last_bpm) < max(0.75, 0.01 * last_bpm):
            continue
        time = 0.0 if not points else round(peaks[start] / envelope_rate, 4)
        if points and time <= points[-1]["time"]:
            continue
        points.append({"time": time, "bpm": round(bpm, 3)})
        last_bpm = bpm
    return points or None


def _signature_dict(signature: tuple[int, int]) -> dict[str, int]:
    return {"numerator": signature[0], "denominator": signature[1]}


def analyze_audio_timing(
    waveform: torch.Tensor | np.ndarray,
    sample_rate: int,
    *,
    tempo_mode: str = "auto",
    tempo_bpm: float | None = None,
    time_signature: tuple[int, int] | None = None,
) -> dict:
    """Estimate timing and resolve optional manual editor overrides.

    The returned dictionary is JSON-ready and intentionally contains both the
    automatic estimate and the effective values used to render MIDI.
    """
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise ValueError("sample_rate must be an integer")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if tempo_mode not in ("auto", "manual"):
        raise ValueError("tempo_mode must be 'auto' or 'manual'")
    if tempo_mode == "manual" and tempo_bpm is None:
        raise ValueError("tempo_bpm is required when tempo_mode='manual'")
    manual_bpm = validate_tempo_bpm(tempo_bpm) if tempo_bpm is not None else None
    if time_signature is not None:
        time_signature = validate_time_signature(time_signature)

    audio = _mono_numpy(waveform)
    duration = min(len(audio) / sample_rate, MAX_MIDI_TIME_SECONDS)
    novelty, envelope_rate, silent = _onset_envelope(audio, sample_rate)
    raw_pulse_bpm, raw_confidence = _estimate_bpm(novelty, envelope_rate, silent)
    raw_beats, raw_strengths = _track_beats(
        novelty, envelope_rate, raw_pulse_bpm, duration
    )
    raw_meter = _infer_meter(raw_strengths)
    octave_adjustment = _choose_octave_adjustment(
        raw_pulse_bpm, raw_confidence, raw_meter
    )
    pulse_bpm = raw_pulse_bpm * octave_adjustment
    if octave_adjustment == 0.5:
        # Re-track at the musically normalized pulse. Reusing every raw pulse
        # would leave beat/downbeat positions and the tempo map at double time.
        estimated_beats, estimated_strengths = _track_beats(
            novelty, envelope_rate, pulse_bpm, duration
        )
        estimated_meter = _infer_meter(estimated_strengths)
    else:
        estimated_beats = raw_beats
        estimated_strengths = raw_strengths
        estimated_meter = raw_meter

    pulse_tempo_map = _tempo_map(
        estimated_beats,
        pulse_bpm,
        estimated_meter.pulse_count,
        raw_confidence,
    )
    onset_tempo_map = _tempo_map_from_onsets(
        novelty, envelope_rate, raw_pulse_bpm, raw_confidence
    )
    if onset_tempo_map is not None:
        pulse_tempo_map = [
            {
                "time": point["time"],
                "bpm": round(point["bpm"] * octave_adjustment, 3),
            }
            for point in onset_tempo_map
        ]
    # If accent inference identifies an eighth-note pulse cycle (6/8 or 7/8),
    # the tracker BPM counts eighths. MIDI tempo is always quarter-note BPM, so
    # normalize it once while retaining the observed eighth-pulse beat markers.
    # A separate octave adjustment establishes a quarter pulse directly and
    # therefore must not be followed by this compound-meter conversion.
    uses_denominator_pulse = (
        octave_adjustment == 1.0 and estimated_meter.signature[1] == 8
    )
    pulse_scale = estimated_meter.signature[1] / 4.0 if uses_denominator_pulse else 1.0
    estimated_bpm = pulse_bpm / pulse_scale
    estimated_tempo_map = [
        {"time": point["time"], "bpm": round(point["bpm"] / pulse_scale, 3)}
        for point in pulse_tempo_map
    ]
    confidence = (
        raw_confidence
        if octave_adjustment == 1.0
        else round(min(0.65, raw_confidence * 0.7), 4)
    )

    effective_bpm = manual_bpm if tempo_mode == "manual" else estimated_bpm
    if tempo_mode == "manual":
        beat_times, strengths = _track_beats(
            novelty, envelope_rate, effective_bpm, duration
        )
        tempo_map = [{"time": 0.0, "bpm": round(effective_bpm, 3)}]
    else:
        beat_times, strengths = estimated_beats, estimated_strengths
        tempo_map = estimated_tempo_map
    effective_signature = time_signature or estimated_meter.signature
    downbeat_times, first_bar_time = _downbeats(
        beat_times,
        strengths,
        effective_signature,
        inferred_pulse_count=(
            estimated_meter.pulse_count
            if tempo_mode == "auto"
            and time_signature is None
            and (estimated_meter.signature[1] == 4 or uses_denominator_pulse)
            else None
        ),
    )

    return {
        "tempo_mode": tempo_mode,
        "bpm": round(float(effective_bpm), 3),
        "effective_bpm": round(float(effective_bpm), 3),
        "estimated_bpm": round(float(estimated_bpm), 3),
        "raw_pulse_bpm": round(float(raw_pulse_bpm), 3),
        "octave_adjustment": octave_adjustment,
        "confidence": confidence,
        "beat_times": beat_times,
        "downbeat_times": downbeat_times,
        "first_bar_time": round(float(first_bar_time), 4),
        "time_signature": _signature_dict(effective_signature),
        "estimated_time_signature": _signature_dict(estimated_meter.signature),
        "meter_pulse_count": estimated_meter.pulse_count,
        "meter_confidence": estimated_meter.confidence,
        "downbeat_confidence": round(confidence * estimated_meter.confidence, 4),
        "used_fallback": bool(silent or confidence < 0.1),
        "tempo_map": tempo_map,
        "estimated_tempo_map": estimated_tempo_map,
        "duration": round(float(duration), 4),
    }
