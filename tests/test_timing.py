"""Focused tests for dependency-light tempo and meter analysis."""

import numpy as np
import pytest

from muscriptor.utils.timing import (
    _choose_octave_adjustment,
    _infer_meter,
    analyze_audio_timing,
)


def _click_track(
    bpm: float,
    duration: float = 16.0,
    sample_rate: int = 8000,
) -> np.ndarray:
    audio = np.zeros(round(duration * sample_rate), dtype=np.float32)
    click = np.hanning(80).astype(np.float32)
    for seconds in np.arange(0.0, duration, 60.0 / bpm):
        start = round(seconds * sample_rate)
        end = min(len(audio), start + len(click))
        audio[start:end] += click[: end - start]
    return audio


@pytest.mark.parametrize("bpm", [60, 90, 120, 150, 180])
def test_estimates_synthetic_click_tempo_without_octave_error(bpm):
    result = analyze_audio_timing(_click_track(bpm), 8000)

    assert result["estimated_bpm"] == pytest.approx(bpm, abs=3.0)
    assert result["confidence"] >= 0.5
    assert result["beat_times"]
    assert result["tempo_map"][0]["time"] == 0.0


def test_manual_tempo_and_signature_override_keep_auto_estimate():
    result = analyze_audio_timing(
        _click_track(120),
        8000,
        tempo_mode="manual",
        tempo_bpm=96,
        time_signature=(6, 8),
    )

    assert result["effective_bpm"] == 96
    assert result["estimated_bpm"] == pytest.approx(120, abs=2)
    assert result["tempo_map"] == [{"time": 0.0, "bpm": 96.0}]
    assert result["time_signature"] == {"numerator": 6, "denominator": 8}


def test_fast_pulse_defaults_to_half_tempo_with_consistent_grid():
    result = analyze_audio_timing(_click_track(214.3, duration=20), 8000)

    assert result["raw_pulse_bpm"] == pytest.approx(214.3, abs=1)
    assert result["octave_adjustment"] == 0.5
    assert result["estimated_bpm"] == pytest.approx(107.15, abs=1)
    assert result["effective_bpm"] == pytest.approx(107.15, abs=1)
    assert result["confidence"] <= 0.65
    expected_beat_seconds = 60.0 / result["effective_bpm"]
    assert np.median(np.diff(result["beat_times"])) == pytest.approx(
        expected_beat_seconds, abs=0.03
    )
    signature = result["time_signature"]
    expected_bar_seconds = (
        signature["numerator"] * 4.0 / signature["denominator"] * expected_beat_seconds
    )
    assert np.median(np.diff(result["downbeat_times"])) == pytest.approx(
        expected_bar_seconds, abs=0.05
    )
    assert result["tempo_map"][0]["bpm"] == pytest.approx(107.15, abs=1)


def test_clear_180_bpm_pulse_is_not_halved():
    result = analyze_audio_timing(_click_track(180, duration=20), 8000)

    assert result["raw_pulse_bpm"] == pytest.approx(180, abs=3)
    assert result["estimated_bpm"] == pytest.approx(180, abs=3)
    assert result["octave_adjustment"] == 1.0


def test_manual_bpm_is_untouched_when_auto_pulse_is_halved():
    result = analyze_audio_timing(
        _click_track(214.3, duration=20),
        8000,
        tempo_mode="manual",
        tempo_bpm=88,
    )

    assert result["raw_pulse_bpm"] == pytest.approx(214.3, abs=1)
    assert result["octave_adjustment"] == 0.5
    assert result["estimated_bpm"] == pytest.approx(107.15, abs=1)
    assert result["effective_bpm"] == 88
    assert result["tempo_map"] == [{"time": 0.0, "bpm": 88.0}]


def test_180_to_200_range_only_halves_at_low_confidence():
    neutral_meter = _infer_meter([1.0] * 16)

    assert _choose_octave_adjustment(190, 0.49, neutral_meter) == 0.5
    assert _choose_octave_adjustment(190, 0.5, neutral_meter) == 1.0
    assert _choose_octave_adjustment(200.1, 0.9, neutral_meter) == 0.5


def test_silence_uses_stable_manual_grid_and_reports_fallback():
    result = analyze_audio_timing(
        np.zeros(80_000, dtype=np.float32),
        8000,
        tempo_mode="manual",
        tempo_bpm=100,
        time_signature=(6, 8),
    )

    assert result["beat_times"][:5] == [0.0, 0.6, 1.2, 1.8, 2.4]
    assert result["downbeat_times"][:3] == [0.0, 1.8, 3.6]
    assert result["confidence"] == 0.0
    assert result["used_fallback"] is True


def test_variable_click_track_produces_sparse_tempo_map():
    sample_rate = 8000
    audio = np.zeros(20 * sample_rate, dtype=np.float32)
    click = np.hanning(80).astype(np.float32)
    times = list(np.arange(0.0, 10.0, 0.5))
    times += list(np.arange(10.0, 20.0, 0.4))
    for seconds in times:
        start = round(seconds * sample_rate)
        audio[start : start + len(click)] += click

    result = analyze_audio_timing(audio, sample_rate)

    assert result["tempo_map"][0]["bpm"] == pytest.approx(120, abs=2)
    assert any(
        point["time"] >= 9 and point["bpm"] == pytest.approx(150, abs=3)
        for point in result["tempo_map"][1:]
    )


@pytest.mark.parametrize(
    ("pulse_count", "signature"),
    [(5, (5, 4)), (7, (7, 8))],
)
def test_infers_accented_odd_meters(pulse_count, signature):
    strengths = ([1.0] + [0.1] * (pulse_count - 1)) * 8
    result = _infer_meter(strengths)

    assert result.signature == signature
    assert result.confidence > 0.25


@pytest.mark.parametrize(("pulse_count", "signature"), [(6, (6, 8)), (7, (7, 8))])
def test_inferred_eighth_note_meter_matches_quarter_bpm_bar_duration(
    pulse_count, signature
):
    sample_rate = 8000
    pulse_bpm = 240.0
    duration = 30.0
    audio = np.zeros(round(duration * sample_rate), dtype=np.float32)
    click = np.hanning(80).astype(np.float32)
    for index, seconds in enumerate(np.arange(0, duration, 60.0 / pulse_bpm)):
        start = round(seconds * sample_rate)
        amplitude = 1.0 if index % pulse_count == 0 else 0.2
        audio[start : start + len(click)] += amplitude * click

    result = analyze_audio_timing(audio, sample_rate)
    downbeats = result["downbeat_times"]
    expected_bar_seconds = (
        signature[0] * 4.0 / signature[1] * 60.0 / result["effective_bpm"]
    )

    assert result["estimated_time_signature"] == {
        "numerator": signature[0],
        "denominator": signature[1],
    }
    assert result["raw_pulse_bpm"] == pytest.approx(pulse_bpm, abs=2)
    assert result["octave_adjustment"] == 1.0
    assert result["effective_bpm"] == pytest.approx(pulse_bpm / 2, abs=2)
    assert np.diff(downbeats[:5]) == pytest.approx(expected_bar_seconds, abs=0.04)


def test_uniform_meter_and_empty_audio_have_safe_fallbacks():
    meter = _infer_meter([1.0] * 16)
    result = analyze_audio_timing(np.zeros((1, 0), dtype=np.float32), 8000)

    assert meter.signature == (4, 4)
    assert meter.confidence == 0.0
    assert result["estimated_bpm"] == 120.0
    assert result["beat_times"] == [0.0]
