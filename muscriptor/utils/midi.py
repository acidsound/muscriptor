"""MIDI output utilities.

The transcription model reports note positions in absolute audio seconds.  A
MIDI file, on the other hand, stores positions in musical ticks and needs an
explicit tempo map to turn those ticks back into seconds.  The helpers in this
module keep the audio timeline fixed while changing that representation.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo

from muscriptor.tokenizer.notes import DRUM_PROGRAM, Note


MIN_TEMPO_BPM = 20.0
MAX_TEMPO_BPM = 400.0
MAX_MIDI_TIME_SECONDS = 24 * 60 * 60.0
SUPPORTED_QUANTIZATION = frozenset(("off", "1/8", "1/16", "1/32"))

TempoPoint = Mapping[str, float] | tuple[float, float]


def _finite_number(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def validate_tempo_bpm(value: float, name: str = "tempo_bpm") -> float:
    """Return a finite BPM within the range supported by the UI/API."""
    bpm = _finite_number(value, name)
    if not MIN_TEMPO_BPM <= bpm <= MAX_TEMPO_BPM:
        raise ValueError(
            f"{name} must be between {MIN_TEMPO_BPM:g} and {MAX_TEMPO_BPM:g}"
        )
    return bpm


def validate_time_signature(value: tuple[int, int]) -> tuple[int, int]:
    """Validate a MIDI-compatible ``(numerator, denominator)`` pair."""
    numerator, denominator = value
    if isinstance(numerator, bool) or not isinstance(numerator, int):
        raise ValueError("time-signature numerator must be an integer")
    if isinstance(denominator, bool) or not isinstance(denominator, int):
        raise ValueError("time-signature denominator must be an integer")
    if not 1 <= numerator <= 32:
        raise ValueError("time-signature numerator must be between 1 and 32")
    if not 1 <= denominator <= 32 or denominator & (denominator - 1):
        raise ValueError(
            "time-signature denominator must be a power of two between 1 and 32"
        )
    return numerator, denominator


def _read_tempo_point(point: TempoPoint, index: int) -> tuple[float, float]:
    if isinstance(point, Mapping):
        try:
            time = point["time"]
            bpm = point["bpm"]
        except KeyError as exc:
            raise ValueError(
                f"tempo_map[{index}] must contain 'time' and 'bpm'"
            ) from exc
    else:
        try:
            time, bpm = point
        except (TypeError, ValueError) as exc:
            raise ValueError(f"tempo_map[{index}] must be a (time, bpm) pair") from exc
    time = _finite_number(time, f"tempo_map[{index}].time")
    bpm = validate_tempo_bpm(bpm, f"tempo_map[{index}].bpm")
    if not 0.0 <= time <= MAX_MIDI_TIME_SECONDS:
        raise ValueError(
            f"tempo_map[{index}].time must be between 0 and "
            f"{MAX_MIDI_TIME_SECONDS:g} seconds"
        )
    return time, bpm


def normalize_tempo_map(
    tempo_bpm: float,
    tempo_map: Sequence[TempoPoint] | None = None,
) -> list[tuple[float, float]]:
    """Validate a tempo map and ensure it has an event at audio time zero.

    User-provided points must be strictly increasing.  If the first point is
    later than zero, ``tempo_bpm`` defines the segment before that point.
    """
    fallback_bpm = validate_tempo_bpm(tempo_bpm)
    points: list[tuple[float, float]] = []
    previous_time = -1.0
    for index, point in enumerate(tempo_map or ()):
        time, bpm = _read_tempo_point(point, index)
        if time <= previous_time:
            raise ValueError("tempo_map times must be strictly increasing")
        points.append((time, bpm))
        previous_time = time
    if not points or points[0][0] > 0.0:
        points.insert(0, (0.0, fallback_bpm))
    return points


class _TempoTimeline:
    """Piecewise-constant BPM map with an absolute seconds-to-ticks integral."""

    def __init__(
        self,
        tempo_bpm: float,
        tempo_map: Sequence[TempoPoint] | None,
        ticks_per_beat: int,
    ) -> None:
        if ticks_per_beat <= 0:
            raise ValueError("ticks_per_beat must be positive")
        self.ticks_per_beat = ticks_per_beat
        self.points = normalize_tempo_map(tempo_bpm, tempo_map)
        self.times = [point[0] for point in self.points]
        self.bpms = [point[1] for point in self.points]
        self.beats_at_point = [0.0]
        for index in range(1, len(self.points)):
            elapsed = self.times[index] - self.times[index - 1]
            beats = self.beats_at_point[-1] + elapsed * self.bpms[index - 1] / 60.0
            self.beats_at_point.append(beats)

    def tick_float(self, seconds: float) -> float:
        seconds = _finite_number(seconds, "time")
        # Negative values are useful for a pickup/bar-grid phase.  The tempo
        # at audio time zero extends backwards solely for that grid math; MIDI
        # notes and tempo-map events themselves remain at non-negative ticks.
        if seconds < 0.0:
            beats = seconds * self.bpms[0] / 60.0
        else:
            index = bisect_right(self.times, seconds) - 1
            beats = self.beats_at_point[index]
            beats += (seconds - self.times[index]) * self.bpms[index] / 60.0
        return beats * self.ticks_per_beat

    def tick(self, seconds: float) -> int:
        # Round the absolute integral exactly once.  Rounding each segment's
        # delta separately causes drift on long/variable-tempo recordings.
        return round(self.tick_float(seconds))


def _quantization_ticks(value: str, ticks_per_beat: int) -> float | None:
    if value not in SUPPORTED_QUANTIZATION:
        choices = ", ".join(sorted(SUPPORTED_QUANTIZATION))
        raise ValueError(f"quantize must be one of: {choices}")
    if value == "off":
        return None
    denominator = int(value.split("/", 1)[1])
    return ticks_per_beat * 4.0 / denominator


def _validate_note(note: Note) -> None:
    if not 0 <= note.pitch <= 127:
        raise ValueError(f"MIDI pitch must be between 0 and 127: {note.pitch}")
    is_drum = note.is_drum or note.program == 1024
    if is_drum:
        if note.program not in (DRUM_PROGRAM, 1024):
            raise ValueError("drum notes must use the drum program")
    elif not 0 <= note.program <= 127:
        raise ValueError(f"MIDI program must be between 0 and 127: {note.program}")
    onset = _finite_number(note.onset, "note onset")
    offset = _finite_number(note.offset, "note offset")
    if not 0.0 <= onset <= MAX_MIDI_TIME_SECONDS:
        raise ValueError("note onset is outside the supported audio range")
    if not onset <= offset <= MAX_MIDI_TIME_SECONDS:
        raise ValueError("note offset must be at or after its onset")


def notes_to_midi(
    notes: list[Note],
    velocity: int = 100,
    tempo_bpm: float = 120,
    *,
    tempo_map: Sequence[TempoPoint] | None = None,
    time_signature: tuple[int, int] = (4, 4),
    first_bar_time: float = 0.0,
    downbeat_times: Iterable[float] | None = None,
    quantize: str = "off",
    quantize_strength: float = 1.0,
    ticks_per_beat: int = 480,
) -> MidiFile:
    """Convert absolute-second notes to a tempo-aware type-0 MIDI file.

    With quantization disabled, changing ``tempo_bpm`` or ``tempo_map`` does
    not stretch the performance: MIDI ticks are calculated from the integral
    of BPM over absolute audio time, so playback recovers the original seconds
    within MIDI tempo/tick quantization error. Quantization explicitly opts
    into snapping note boundaries to the musical grid.
    """
    if isinstance(velocity, bool) or not isinstance(velocity, int):
        raise ValueError("velocity must be an integer")
    if not 1 <= velocity <= 127:
        raise ValueError("velocity must be between 1 and 127")
    numerator, denominator = validate_time_signature(time_signature)
    first_bar_time = _finite_number(first_bar_time, "first_bar_time")
    if not -MAX_MIDI_TIME_SECONDS <= first_bar_time <= MAX_MIDI_TIME_SECONDS:
        raise ValueError("first_bar_time is outside the supported audio range")
    strength = _finite_number(quantize_strength, "quantize_strength")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("quantize_strength must be between 0 and 1")

    timeline = _TempoTimeline(tempo_bpm, tempo_map, ticks_per_beat)
    grid_ticks = _quantization_ticks(quantize, ticks_per_beat)
    grid_origin_tick = timeline.tick_float(first_bar_time)

    def event_tick(seconds: float) -> int:
        original = timeline.tick_float(seconds)
        if grid_ticks is not None and strength > 0.0:
            nearest = (
                grid_origin_tick
                + round((original - grid_origin_tick) / grid_ticks) * grid_ticks
            )
            original += (nearest - original) * strength
        return max(0, round(original))

    # (absolute tick, stable priority, insertion order, message).  Priorities
    # make metadata precede channel events and note-offs precede note-ons at a
    # shared tick, independent of the order in which notes arrived.
    scheduled: list[tuple[int, int, int, Message | MetaMessage]] = []
    insertion_order = 0

    def schedule(tick: int, priority: int, message: Message | MetaMessage) -> None:
        nonlocal insertion_order
        scheduled.append((tick, priority, insertion_order, message))
        insertion_order += 1

    # Multiple closely-spaced tempo changes can round to the same MIDI tick.
    # MIDI cannot represent their sub-tick interval, so retain only the last
    # effective setting at that tick.  There is always a set_tempo at tick 0.
    tempo_by_tick: dict[int, float] = {}
    for seconds, bpm in timeline.points:
        tempo_by_tick[timeline.tick(seconds)] = bpm
    for tick, bpm in sorted(tempo_by_tick.items()):
        schedule(tick, 0, MetaMessage("set_tempo", tempo=bpm2tempo(bpm)))
    schedule(
        0,
        1,
        MetaMessage(
            "time_signature",
            numerator=numerator,
            denominator=denominator,
            clocks_per_click=(36 if denominator == 8 and numerator % 3 == 0 else 24),
            notated_32nd_notes_per_beat=8,
        ),
    )

    marker_seconds = list(downbeat_times) if downbeat_times is not None else []
    if not marker_seconds:
        marker_seconds = []
        marker_tick = timeline.tick(first_bar_time)
        bars_forward = 0
        if marker_tick < 0:
            bar_length = ticks_per_beat * numerator * 4.0 / denominator
            bars_forward = math.ceil(-marker_tick / bar_length)
            marker_tick += bars_forward * round(bar_length)
        schedule(
            max(0, marker_tick),
            2,
            MetaMessage("marker", text=f"Bar {1 + bars_forward}"),
        )
    else:
        previous = -math.inf
        for index, value in enumerate(marker_seconds):
            seconds = _finite_number(value, f"downbeat_times[{index}]")
            if seconds <= previous:
                raise ValueError("downbeat_times must be strictly increasing")
            if not -MAX_MIDI_TIME_SECONDS <= seconds <= MAX_MIDI_TIME_SECONDS:
                raise ValueError("downbeat time is outside the supported audio range")
            marker_seconds[index] = seconds
            previous = seconds

    marker_ticks: set[int] = set()
    for bar_index, seconds in enumerate(marker_seconds):
        tick = timeline.tick(seconds)
        if tick < 0 or tick in marker_ticks:
            continue
        marker_ticks.add(tick)
        schedule(tick, 2, MetaMessage("marker", text=f"Bar {bar_index + 1}"))

    for note in notes:
        _validate_note(note)

    programs = sorted(
        {note.program for note in notes if not (note.is_drum or note.program == 1024)}
    )
    available_channels = iter(list(range(0, 9)) + list(range(10, 16)))
    program_to_channel: dict[int, int] = {}
    for program in programs:
        program_to_channel[program] = next(available_channels, 15)
        schedule(
            0,
            3,
            Message(
                "program_change",
                program=program,
                channel=program_to_channel[program],
            ),
        )
    if any(note.is_drum or note.program == 1024 for note in notes):
        schedule(0, 3, Message("program_change", program=0, channel=9))

    for note in notes:
        is_drum = note.is_drum or note.program == 1024
        channel = 9 if is_drum else program_to_channel[note.program]
        onset_tick = event_tick(note.onset)
        if is_drum:
            # Drum Note objects often have offset == onset; give the trigger a
            # short, audible gate just like the legacy note_event2midi path.
            raw_offset = max(note.offset, note.onset + 0.01)
            offset_tick = event_tick(raw_offset)
        else:
            offset_tick = event_tick(note.offset)
        offset_tick = max(onset_tick + 1, offset_tick)
        schedule(
            offset_tick,
            4,
            Message("note_off", note=note.pitch, velocity=0, channel=channel),
        )
        schedule(
            onset_tick,
            5,
            Message("note_on", note=note.pitch, velocity=velocity, channel=channel),
        )

    scheduled.sort(key=lambda item: (item[0], item[1], item[2]))
    midi = MidiFile(ticks_per_beat=ticks_per_beat, type=0)
    track = MidiTrack()
    midi.tracks.append(track)
    current_tick = 0
    for absolute_tick, _priority, _order, message in scheduled:
        message.time = absolute_tick - current_tick
        track.append(message)
        current_tick = absolute_tick
    track.append(MetaMessage("end_of_track", time=0))
    return midi


def save_midi(
    notes: list[Note],
    path: str | Path,
    velocity: int = 100,
    tempo_bpm: float = 120,
    **kwargs,
) -> None:
    """Save a list of Note objects as a MIDI file."""
    midi = notes_to_midi(notes, velocity=velocity, tempo_bpm=tempo_bpm, **kwargs)
    midi.save(str(path))
