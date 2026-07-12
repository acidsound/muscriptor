"""Hermetic tests for the FastAPI transcription server.

Uses a fake transcriber so no weights / audio decoding is required.
"""

import base64
import json
import wave
from pathlib import Path
from unittest.mock import create_autospec

import pytest
from fastapi.testclient import TestClient

from muscriptor.events import NoteEndEvent, NoteStartEvent, ProgressEvent
from muscriptor.server import _TranscriptionQueue, create_app, event_to_dict
from muscriptor.transcription_model import TranscriptionModel


FAKE_MIDI = b"FAKE_MIDI_BYTES"


def make_model(events=(), midi=FAKE_MIDI):
    """A mock standing in for TranscriptionModel.

    Autospec'd against the real class so the mock fakes isinstance and keeps
    method signatures in sync with what the server calls — but no weights or
    audio decoding are loaded.
    """
    model = create_autospec(TranscriptionModel, instance=True)
    model.transcribe.return_value = list(events)
    model.events_to_midi_bytes.return_value = midi
    return model


def _wav_bytes(tmp_path: Path) -> bytes:
    """Write a tiny silent WAV so the upload payload is a real file."""
    p = tmp_path / "silent.wav"
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return p.read_bytes()


def _flac_bytes(sample_rate: int = 22050, n_frames: int = 1600) -> bytes:
    """Encode a tiny silent mono FLAC in memory via soundfile (non-WAV path)."""
    import io

    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(n_frames, dtype="float32"), sample_rate, format="FLAC")
    return buf.getvalue()


def _parse_sse(body: str) -> list[dict]:
    """Parse SSE `data: <json>` lines into a list of dicts."""
    out: list[dict] = []
    for chunk in body.split("\n\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        assert chunk.startswith("data: "), f"unexpected SSE chunk: {chunk!r}"
        out.append(json.loads(chunk[len("data: ") :]))
    return out


def test_event_to_dict_start_and_end():
    start = NoteStartEvent(pitch=60, start_time=0.5, index=0, instrument="piano")
    end = NoteEndEvent(end_time=1.5, start_event=start)
    assert event_to_dict(start) == {
        "type": "start",
        "pitch": 60,
        "start_time": 0.5,
        "index": 0,
        "instrument": "piano",
    }
    assert event_to_dict(end) == {
        "type": "end",
        "end_time": 1.5,
        "start_event_index": 0,
    }


def test_transcription_queue_is_fifo_and_reports_waiting_positions():
    queue = _TranscriptionQueue(max_waiting=2)
    first = queue.enqueue()
    second = queue.enqueue()

    with pytest.raises(OverflowError):
        queue.enqueue()

    assert queue.position(first) == 1
    assert queue.position(second) == 2
    assert queue.try_start(second) is False
    assert queue.try_start(first) is True
    assert queue.position(first) == 0
    assert queue.position(second) == 1

    third = queue.enqueue()
    assert queue.position(third) == 2
    queue.finish(first)
    assert queue.try_start(third) is False
    assert queue.try_start(second) is True
    queue.finish(second)
    assert queue.try_start(third) is True


def test_transcription_queue_removes_disconnected_waiter():
    queue = _TranscriptionQueue(max_waiting=2)
    first = queue.enqueue()
    second = queue.enqueue()
    assert queue.try_start(first) is True

    queue.finish(second)

    assert queue.position(second) is None
    assert queue.snapshot() == (True, 0)


def test_transcribe_rejects_upload_over_limit(tmp_path):
    client = TestClient(create_app(make_model(), max_upload_bytes=100))

    response = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )

    assert response.status_code == 413
    assert "upload exceeds" in response.json()["detail"]


def test_transcribe_rejects_audio_over_duration_limit(tmp_path):
    client = TestClient(create_app(make_model(), max_audio_seconds=0.05))

    response = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )

    assert response.status_code == 413
    assert "duration exceeds" in response.json()["detail"]


def test_transcribe_streams_sse_events(tmp_path):
    s0 = NoteStartEvent(pitch=60, start_time=0.0, index=0, instrument="piano")
    s1 = NoteStartEvent(pitch=64, start_time=0.1, index=1, instrument="guitar")
    events = [
        s0,
        NoteEndEvent(end_time=0.5, start_event=s0),
        s1,
        NoteEndEvent(end_time=0.6, start_event=s1),
    ]
    model = make_model(events)
    client = TestClient(create_app(model))

    payload = _wav_bytes(tmp_path)
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", payload, "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    parsed = _parse_sse(resp.text)
    # A start marker precedes timing, note events, and trailing MIDI bytes.
    assert parsed[0] == {"type": "started"}
    assert parsed[1]["type"] == "timing"
    assert parsed[1]["effective_bpm"] == 120
    assert parsed[2:-1] == [event_to_dict(e) for e in events]
    assert parsed[-1] == {
        "type": "midi",
        "data": base64.b64encode(FAKE_MIDI).decode("ascii"),
    }
    assert model.transcribe.call_count == 1


def test_transcribe_forwards_progress(tmp_path):
    s0 = NoteStartEvent(pitch=60, start_time=0.0, index=0, instrument="piano")
    events = [
        ProgressEvent(completed=0, total=2),
        s0,
        NoteEndEvent(end_time=0.5, start_event=s0),
        ProgressEvent(completed=1, total=2),
        ProgressEvent(completed=2, total=2),
    ]
    model = make_model(events)
    client = TestClient(create_app(model))

    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    parsed = _parse_sse(resp.text)

    # Progress events surface as their own SSE type, interleaved with notes.
    assert {"type": "progress", "completed": 0, "total": 2} in parsed
    assert {"type": "progress", "completed": 2, "total": 2} in parsed
    # ...but are kept out of the note list the MIDI file is built from.
    (built,) = model.events_to_midi_bytes.call_args.args
    assert all(not isinstance(e, ProgressEvent) for e in built)


def test_transcribe_empty_stream(tmp_path):
    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    # No notes, but start, timing, and the trailing MIDI event are still emitted.
    parsed = _parse_sse(resp.text)
    assert parsed[0] == {"type": "started"}
    assert parsed[1]["type"] == "timing"
    assert parsed[2] == {
        "type": "midi",
        "data": base64.b64encode(FAKE_MIDI).decode("ascii"),
    }


def test_transcribe_missing_file():
    client = TestClient(create_app(make_model()))
    resp = client.post("/transcribe")
    assert resp.status_code == 422


def test_transcribe_passes_tensor_not_path(tmp_path):
    """Server must hand the model an in-memory (tensor, sr) tuple — no disk."""
    import torch

    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    audio = model.transcribe.call_args.args[0]
    assert isinstance(audio, tuple)
    tensor, sr = audio
    assert isinstance(tensor, torch.Tensor)
    assert sr == 16000
    assert tensor.shape[-1] == 1600  # samples we wrote


def test_transcribe_rejects_invalid_wav():
    # An undecodable upload is the client's fault: the endpoint reports 400.
    client = TestClient(create_app(make_model()), raise_server_exceptions=False)
    resp = client.post(
        "/transcribe",
        files={"file": ("garbage.wav", b"not a wav at all", "audio/wav")},
    )
    assert resp.status_code == 400


def test_transcribe_accepts_non_wav_audio():
    """A non-WAV upload (FLAC) decodes via soundfile and reaches the model."""
    import torch

    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("clip.flac", _flac_bytes(sample_rate=22050), "audio/flac")},
    )
    assert resp.status_code == 200
    audio = model.transcribe.call_args.args[0]
    assert isinstance(audio, tuple)
    tensor, sr = audio
    assert isinstance(tensor, torch.Tensor)
    # Decoded by soundfile, not resampled by the server — sample rate preserved.
    assert sr == 22050
    assert tensor.shape[-1] == 1600


def test_transcribe_rejects_undecodable_file():
    """Bytes that are neither WAV nor anything libsndfile reads → 400."""
    client = TestClient(create_app(make_model()), raise_server_exceptions=False)
    resp = client.post(
        "/transcribe",
        files={"file": ("mystery.mp3", b"\x00\x01 not audio \x02\x03", "audio/mpeg")},
    )
    assert resp.status_code == 400


def test_transcribe_manual_timing_override_is_first_and_used_for_midi(tmp_path):
    model = make_model()
    client = TestClient(create_app(model))

    response = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
        data={
            "tempo_mode": "manual",
            "tempo_bpm": "96",
            "time_signature": "3/4",
        },
    )

    assert response.status_code == 200
    timing = _parse_sse(response.text)[1]
    assert timing["type"] == "timing"
    assert timing["tempo_mode"] == "manual"
    assert timing["effective_bpm"] == 96
    assert timing["estimated_bpm"] == 120
    assert timing["time_signature"] == {"numerator": 3, "denominator": 4}
    kwargs = model.events_to_midi_bytes.call_args.kwargs
    assert kwargs["tempo_bpm"] == 96
    assert kwargs["time_signature"] == (3, 4)
    assert kwargs["tempo_map"] == [{"time": 0.0, "bpm": 96.0}]


def test_transcribe_rejects_invalid_timing_form(tmp_path):
    client = TestClient(create_app(make_model()))
    payload = _wav_bytes(tmp_path)

    missing_bpm = client.post(
        "/transcribe",
        files={"file": ("silent.wav", payload, "audio/wav")},
        data={"tempo_mode": "manual"},
    )
    bad_signature = client.post(
        "/transcribe",
        files={"file": ("silent.wav", payload, "audio/wav")},
        data={"time_signature": "4/3"},
    )

    assert missing_bpm.status_code == 400
    assert bad_signature.status_code == 400


def _render_payload(*, tempo_mode="constant", duration=2.0):
    return {
        "events": [
            {
                "type": "start",
                "pitch": 60,
                "start_time": 0.25,
                "index": 0,
                "instrument": "acoustic_piano",
            },
            {"type": "end", "end_time": 1.01, "start_event_index": 0},
        ],
        "timing": {
            "tempo_mode": tempo_mode,
            "bpm": 110,
            "tempo_map": [
                {"time": 0.0, "bpm": 100},
                {"time": 0.75, "bpm": 130},
            ],
            "time_signature": {"numerator": 7, "denominator": 8},
            "first_bar_time": -0.25,
            "quantize": "1/16",
            "quantize_strength": 0.5,
            "duration": duration,
        },
    }


def test_render_midi_returns_raw_bytes_without_transcribing():
    model = make_model()
    client = TestClient(create_app(model))

    response = client.post("/render-midi", json=_render_payload(tempo_mode="map"))

    assert response.status_code == 200
    assert response.content == FAKE_MIDI
    assert response.headers["content-type"].startswith("audio/midi")
    assert "transcription.mid" in response.headers["content-disposition"]
    model.transcribe.assert_not_called()
    kwargs = model.events_to_midi_bytes.call_args.kwargs
    assert kwargs["tempo_map"] == [
        {"time": 0.0, "bpm": 100.0},
        {"time": 0.75, "bpm": 130.0},
    ]
    assert kwargs["time_signature"] == (7, 8)
    assert kwargs["first_bar_time"] == -0.25
    assert kwargs["quantize"] == "1/16"
    assert kwargs["quantize_strength"] == 0.5
    # Detected downbeats are intentionally not reused after timing edits.
    assert kwargs["downbeat_times"] is None


def test_render_midi_constant_mode_ignores_supplied_estimate_map():
    model = make_model()
    client = TestClient(create_app(model))

    response = client.post("/render-midi", json=_render_payload(tempo_mode="constant"))

    assert response.status_code == 200
    assert model.events_to_midi_bytes.call_args.kwargs["tempo_map"] is None
    assert model.events_to_midi_bytes.call_args.kwargs["tempo_bpm"] == 110


def test_render_midi_accepts_note_gate_just_past_source_duration():
    model = make_model()
    client = TestClient(create_app(model))
    payload = _render_payload(tempo_mode="map", duration=1.0)

    response = client.post("/render-midi", json=payload)

    assert response.status_code == 200


def test_render_midi_supports_empty_conductor_only_file():
    model = make_model()
    client = TestClient(create_app(model))
    payload = {
        "events": [],
        "timing": {
            "tempo_mode": "constant",
            "bpm": 120,
            "time_signature": {"numerator": 4, "denominator": 4},
            "first_bar_time": 0,
            "duration": 0,
        },
    }

    response = client.post("/render-midi", json=payload)

    assert response.status_code == 200
    assert response.content == FAKE_MIDI
    model.transcribe.assert_not_called()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload["timing"].update(
            {"time_signature": {"numerator": 4, "denominator": 3}}
        ),
        lambda payload: payload["timing"].update(
            {
                "tempo_map": [
                    {"time": 0.5, "bpm": 120},
                    {"time": 0.25, "bpm": 121},
                ]
            }
        ),
        lambda payload: payload["events"][1].update({"start_event_index": 99}),
        lambda payload: payload["events"][0].update({"instrument": "kazoo"}),
        lambda payload: payload["timing"].update(
            {"tempo_mode": "map", "tempo_map": []}
        ),
    ],
)
def test_render_midi_rejects_invalid_semantics(mutate):
    model = make_model()
    client = TestClient(create_app(model))
    payload = _render_payload(tempo_mode="map")
    mutate(payload)

    response = client.post("/render-midi", json=payload)

    assert response.status_code == 400
    model.events_to_midi_bytes.assert_not_called()
