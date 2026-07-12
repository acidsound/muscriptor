"""Tests for muscriptor/utils/midi.py."""

import tempfile
from pathlib import Path

import pytest
from mido import MidiFile, bpm2tempo, tick2second

from muscriptor.tokenizer.notes import Note
from muscriptor.utils.midi import notes_to_midi, save_midi


def _sample_notes():
    return [
        Note(is_drum=False, program=0, onset=0.0, offset=0.5, pitch=60),
        Note(is_drum=False, program=0, onset=0.5, offset=1.0, pitch=64),
        Note(is_drum=True, program=128, onset=0.0, offset=0.01, pitch=36),
    ]


def _absolute_messages(midi):
    tick = 0
    result = []
    for message in midi.tracks[0]:
        tick += message.time
        result.append((tick, message))
    return result


def _note_on_seconds(midi):
    tempo = 500_000
    seconds = 0.0
    result = []
    for message in midi.tracks[0]:
        seconds += tick2second(message.time, midi.ticks_per_beat, tempo)
        if message.type == "set_tempo":
            tempo = message.tempo
        elif message.type == "note_on" and message.velocity:
            result.append(seconds)
    return result


def test_notes_to_midi_returns_midi_file():
    midi = notes_to_midi(_sample_notes())
    assert isinstance(midi, MidiFile)


def test_notes_to_midi_has_tracks():
    midi = notes_to_midi(_sample_notes())
    assert len(midi.tracks) > 0


def test_notes_to_midi_custom_tempo():
    midi = notes_to_midi(_sample_notes(), tempo_bpm=90)
    assert isinstance(midi, MidiFile)

    tempo_messages = [
        message for message in midi.tracks[0] if message.type == "set_tempo"
    ]
    assert tempo_messages[0].tempo == bpm2tempo(90)


def test_notes_to_midi_empty_notes():
    midi = notes_to_midi([])
    assert isinstance(midi, MidiFile)


def test_save_midi_creates_file():
    notes = _sample_notes()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "out.mid"
        save_midi(notes, path)
        assert path.exists()
        assert path.stat().st_size > 0


def test_save_midi_is_valid_midi():
    notes = _sample_notes()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "out.mid"
        save_midi(notes, path)
        loaded = MidiFile(str(path))
        assert len(loaded.tracks) > 0


def test_save_midi_string_path():
    notes = _sample_notes()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = str(Path(tmpdir) / "out.mid")
        save_midi(notes, path)
        assert Path(path).exists()


def test_midi_contains_conductor_metadata_before_notes():
    midi = notes_to_midi(
        _sample_notes(),
        tempo_bpm=90,
        time_signature=(3, 4),
        first_bar_time=0.25,
        downbeat_times=[0.25, 2.25],
    )
    absolute = _absolute_messages(midi)

    assert absolute[0][1].type == "set_tempo"
    assert absolute[1][1].type == "time_signature"
    assert absolute[1][1].numerator == 3
    assert absolute[1][1].denominator == 4
    assert [message.text for _, message in absolute if message.type == "marker"] == [
        "Bar 1",
        "Bar 2",
    ]
    first_note_index = next(
        index
        for index, (_, message) in enumerate(absolute)
        if message.type == "note_on"
    )
    assert all(
        message.type in ("set_tempo", "time_signature", "program_change")
        for _, message in absolute[:first_note_index]
    )


def test_variable_tempo_map_preserves_absolute_note_seconds():
    notes = [
        Note(False, 0, 0.37, 1.21, 60),
        Note(False, 0, 1.93, 2.71, 64),
        Note(False, 0, 3.14, 3.62, 67),
    ]
    midi = notes_to_midi(
        notes,
        tempo_bpm=120,
        tempo_map=[
            {"time": 0.0, "bpm": 120.0},
            {"time": 0.73, "bpm": 93.0},
            {"time": 1.91, "bpm": 140.0},
            {"time": 2.333, "bpm": 77.0},
        ],
    )

    actual = _note_on_seconds(midi)
    assert actual == pytest.approx([0.37, 1.93, 3.14], abs=0.003)


def test_same_tick_note_off_precedes_note_on():
    midi = notes_to_midi(
        [
            Note(False, 0, 0.0, 0.5, 60),
            Note(False, 0, 0.5, 1.0, 60),
        ],
        tempo_bpm=120,
    )
    at_boundary = [
        message.type
        for tick, message in _absolute_messages(midi)
        if tick == 480 and message.type in ("note_on", "note_off")
    ]

    assert at_boundary == ["note_off", "note_on"]


def test_quantization_is_explicit_and_supports_partial_strength():
    note = Note(False, 0, 0.13, 0.38, 60)
    fully = notes_to_midi([note], tempo_bpm=120, quantize="1/16", quantize_strength=1.0)
    halfway = notes_to_midi(
        [note], tempo_bpm=120, quantize="1/16", quantize_strength=0.5
    )

    full_on = next(
        tick for tick, message in _absolute_messages(fully) if message.type == "note_on"
    )
    half_on = next(
        tick
        for tick, message in _absolute_messages(halfway)
        if message.type == "note_on"
    )
    assert full_on == 120  # 0.125 seconds at 120 BPM
    assert full_on < half_on < round(0.13 * 960)


def test_negative_bar_phase_does_not_shift_notes_and_still_marks_visible_bar():
    midi = notes_to_midi(
        [Note(False, 0, 0.25, 0.5, 60)],
        tempo_bpm=120,
        time_signature=(4, 4),
        first_bar_time=-0.5,
    )
    absolute = _absolute_messages(midi)

    note_tick = next(tick for tick, message in absolute if message.type == "note_on")
    marker = next(
        (tick, message) for tick, message in absolute if message.type == "marker"
    )
    assert note_tick == 240
    assert marker[0] == 1440  # next 4/4 downbeat is 1.5 seconds into audio
    assert marker[1].text == "Bar 2"


def test_same_tick_tempo_points_are_deduplicated():
    midi = notes_to_midi(
        [],
        tempo_bpm=120,
        tempo_map=[
            {"time": 0.0001, "bpm": 90},
            {"time": 0.0002, "bpm": 100},
        ],
    )
    at_zero = [
        message
        for tick, message in _absolute_messages(midi)
        if tick == 0 and message.type == "set_tempo"
    ]

    assert len(at_zero) == 1
    assert at_zero[0].tempo == bpm2tempo(100)


def test_legacy_program_1024_sentinel_still_routes_to_drums():
    midi = notes_to_midi([Note(False, 1024, 0.0, 0.0, 36)])
    note_on = next(
        message for _, message in _absolute_messages(midi) if message.type == "note_on"
    )
    assert note_on.channel == 9
