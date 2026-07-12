"""FastAPI server exposing transcription as an SSE event stream.

POST /transcribe with an audio file (multipart/form-data field `file`; WAV,
or any format soundfile/libsndfile can read — mp3, flac, ogg, m4a, …) returns
`text/event-stream`. Each event's data is a JSON dict tagged by `type`:
An initial `timing` event contains the automatic estimate and effective editor
settings. It is followed by `start` / `end` note events (same shape as
`muscriptor.main._event_to_dict`), `progress` chunk anchors
(`{completed, total}`), and a final `midi` event carrying the base64-encoded
.mid file.
"""

import asyncio
import base64
import dataclasses
import io
import json
import math
import os
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from muscriptor.events import NoteEndEvent, NoteStartEvent, ProgressEvent
from muscriptor.soundfonts import SF3_URL
from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES
from muscriptor.transcription_model import TranscriptionModel
from muscriptor.utils.audio import _read_non_wav_file, _read_wav_file
from muscriptor.utils.download import download_if_necessary
from muscriptor.utils.midi import (
    MAX_MIDI_TIME_SECONDS,
    MAX_TEMPO_BPM,
    MIN_TEMPO_BPM,
    validate_tempo_bpm,
    validate_time_signature,
)
from muscriptor.utils.timing import analyze_audio_timing


class _ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TempoPointPayload(_ApiModel):
    time: float = Field(ge=0.0, le=MAX_MIDI_TIME_SECONDS)
    bpm: float = Field(ge=MIN_TEMPO_BPM, le=MAX_TEMPO_BPM)


class TimeSignaturePayload(_ApiModel):
    numerator: int = Field(ge=1, le=32)
    denominator: int = Field(ge=1, le=32)


class TimingSettingsPayload(_ApiModel):
    tempo_mode: Literal["constant", "map"] = "constant"
    bpm: float = Field(default=120.0, ge=MIN_TEMPO_BPM, le=MAX_TEMPO_BPM)
    tempo_map: list[TempoPointPayload] = Field(default_factory=list, max_length=2048)
    time_signature: TimeSignaturePayload = Field(
        default_factory=lambda: TimeSignaturePayload(numerator=4, denominator=4)
    )
    first_bar_time: float = Field(
        default=0.0,
        ge=-MAX_MIDI_TIME_SECONDS,
        le=MAX_MIDI_TIME_SECONDS,
    )
    downbeat_times: list[float] = Field(default_factory=list, max_length=20_000)
    quantize: Literal["off", "1/8", "1/16", "1/32"] = "off"
    quantize_strength: float = Field(default=1.0, ge=0.0, le=1.0)
    duration: float | None = Field(default=None, ge=0.0, le=MAX_MIDI_TIME_SECONDS)


class NoteStartPayload(_ApiModel):
    type: Literal["start"]
    pitch: int = Field(ge=0, le=127)
    start_time: float = Field(ge=0.0, le=MAX_MIDI_TIME_SECONDS)
    index: int = Field(ge=0, le=1_000_000)
    instrument: str = Field(min_length=1, max_length=128)


class NoteEndPayload(_ApiModel):
    type: Literal["end"]
    end_time: float = Field(ge=0.0, le=MAX_MIDI_TIME_SECONDS)
    start_event_index: int = Field(ge=0, le=1_000_000)


class RenderMidiPayload(_ApiModel):
    events: list[NoteStartPayload | NoteEndPayload] = Field(max_length=100_000)
    timing: TimingSettingsPayload


def _parse_time_signature_form(value: str) -> tuple[int, int] | None:
    normalized = value.strip().lower()
    if normalized == "auto":
        return None
    pieces = normalized.split("/")
    if len(pieces) != 2 or not all(piece.isdecimal() for piece in pieces):
        raise ValueError("time_signature must be 'auto' or N/D")
    return validate_time_signature((int(pieces[0]), int(pieces[1])))


def _known_instrument(name: str) -> bool:
    if name == "drums" or name in MT3_FULL_PLUS_GROUP_NAMES:
        return True
    if name.startswith("program_"):
        suffix = name.removeprefix("program_")
        return suffix.isdecimal() and 0 <= int(suffix) <= 127
    return False


def _render_events(
    payload: RenderMidiPayload,
) -> tuple[list[NoteStartEvent | NoteEndEvent], float]:
    """Validate matching/index semantics and rebuild public event dataclasses."""
    events: list[NoteStartEvent | NoteEndEvent] = []
    starts: dict[int, NoteStartEvent] = {}
    ended: set[int] = set()
    last_time = 0.0
    for item in payload.events:
        if isinstance(item, NoteStartPayload):
            if item.index in starts:
                raise ValueError(f"duplicate start event index: {item.index}")
            if not _known_instrument(item.instrument):
                raise ValueError(f"unknown instrument name: {item.instrument!r}")
            event = NoteStartEvent(
                pitch=item.pitch,
                start_time=item.start_time,
                index=item.index,
                instrument=item.instrument,
            )
            starts[item.index] = event
            events.append(event)
            last_time = max(last_time, item.start_time)
        else:
            start = starts.get(item.start_event_index)
            if start is None:
                raise ValueError(
                    f"end event references unknown start index: "
                    f"{item.start_event_index}"
                )
            if item.start_event_index in ended:
                raise ValueError(
                    f"duplicate end event for start index: {item.start_event_index}"
                )
            if item.end_time < start.start_time:
                raise ValueError(
                    f"end_time precedes start_time for index {item.start_event_index}"
                )
            ended.add(item.start_event_index)
            events.append(NoteEndEvent(end_time=item.end_time, start_event=start))
            last_time = max(last_time, item.end_time)
    missing = sorted(set(starts) - ended)
    if missing:
        preview = ", ".join(str(index) for index in missing[:5])
        raise ValueError(f"start event(s) have no matching end: {preview}")
    return events, last_time


def _validate_render_timing(timing: TimingSettingsPayload, duration: float) -> None:
    signature = (timing.time_signature.numerator, timing.time_signature.denominator)
    validate_time_signature(signature)
    # The model's minimum drum/final-note gate can end a few milliseconds past
    # decoded audio. Preserve that authoritative event instead of rejecting an
    # otherwise valid edit payload whose source duration is slightly shorter.
    horizon = max(timing.duration or 0.0, duration)
    if timing.tempo_mode == "map" and not timing.tempo_map:
        raise ValueError("tempo_map is required when tempo_mode='map'")
    previous = -1.0
    for point in timing.tempo_map:
        if point.time <= previous:
            raise ValueError("tempo_map times must be strictly increasing")
        if point.time > horizon and point.time != 0.0:
            raise ValueError("tempo_map cannot extend past timing.duration")
        previous = point.time
    previous = -math.inf
    for time_value in timing.downbeat_times:
        if not math.isfinite(time_value):
            raise ValueError("downbeat times must be finite")
        if time_value <= previous:
            raise ValueError("downbeat_times must be strictly increasing")
        if time_value > horizon:
            raise ValueError("downbeat_times cannot extend past timing.duration")
        if time_value < -MAX_MIDI_TIME_SECONDS:
            raise ValueError("downbeat time is outside the supported range")
        previous = time_value
    if timing.first_bar_time > horizon and timing.first_bar_time != 0.0:
        raise ValueError("first_bar_time cannot extend past timing.duration")


def _make_release_once(lock: threading.Lock):
    """Return a callable that releases `lock` at most once.

    Safe to call from multiple cleanup paths (generator finally + response
    background task), possibly from different threads, without risking a
    double-release RuntimeError.
    """
    guard = threading.Lock()
    released = False

    def release():
        nonlocal released
        with guard:
            if released:
                return
            released = True
        lock.release()

    return release


def event_to_dict(ev: NoteStartEvent | NoteEndEvent) -> dict:
    if isinstance(ev, NoteStartEvent):
        return {"type": "start", **dataclasses.asdict(ev)}
    return {
        "type": "end",
        "end_time": ev.end_time,
        "start_event_index": ev.start_event_index,
    }


def create_app(model: TranscriptionModel, web_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="muscriptor")

    transcribe_lock = threading.Lock()
    lock_timeout_s = 60.0
    # Cancel event of the run currently holding the lock (or the last one to
    # have held it). A new /transcribe request sets it so an in-flight run
    # stops at its next event boundary instead of transcribing to completion
    # for a client that has moved on. This must not rely on TCP disconnects:
    # aborts don't always reach us (e.g. port forwards / proxies that keep the
    # upstream connection open after the browser aborts).
    cancel_guard = threading.Lock()
    current_cancel: threading.Event | None = None
    request_generation = 0

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/instruments")
    async def list_instruments():
        return {"instruments": list(MT3_FULL_PLUS_GROUP_NAMES.keys())}

    @app.get("/soundfonts/MuseScore_General.sf3")
    async def soundfont() -> FileResponse:
        """Compressed soundfont for the web UI's in-browser synthesizer.

        Fetched from SF3_URL on first request (in a worker thread, so the
        event loop keeps serving) and cached locally.
        """
        path = await asyncio.to_thread(download_if_necessary, SF3_URL)
        return FileResponse(path, media_type="application/octet-stream")

    @app.post("/transcribe")
    async def transcribe(
        file: Annotated[UploadFile, File()],
        instruments: Annotated[list[str], Form(default_factory=list)],
        tempo_mode: Annotated[str, Form()] = "auto",
        tempo_bpm: Annotated[float | None, Form()] = None,
        time_signature: Annotated[str, Form()] = "auto",
    ) -> StreamingResponse:
        nonlocal current_cancel, request_generation
        data = await file.read()
        # PCM WAV goes through the stdlib reader (keeps WAV decoding byte-for-byte
        # identical to the CLI); anything that isn't a readable WAV (mp3, flac,
        # ogg, m4a, …) falls back to soundfile/libsndfile. A genuinely
        # undecodable upload (corrupt/truncated file, or a format libsndfile
        # can't read) is the client's fault, so report it as a 400 rather than
        # letting it surface as a 500.
        try:
            wav, sr = _read_wav_file(io.BytesIO(data))
        except (wave.Error, EOFError):
            try:
                wav, sr = _read_non_wav_file(io.BytesIO(data))
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"could not decode audio file '{file.filename}': {e}",
                ) from e

        unknown = [n for n in instruments if n not in MT3_FULL_PLUS_GROUP_NAMES]
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"unknown instrument name(s): {', '.join(unknown)}",
            )

        try:
            if tempo_mode not in ("auto", "manual"):
                raise ValueError("tempo_mode must be 'auto' or 'manual'")
            if tempo_mode == "manual" and tempo_bpm is None:
                raise ValueError("tempo_bpm is required when tempo_mode='manual'")
            if tempo_bpm is not None:
                validate_tempo_bpm(tempo_bpm)
            parsed_time_signature = _parse_time_signature_form(time_signature)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Establish newest-request ordering before launching the parallel CPU
        # analysis. Otherwise an older, slower analysis could finish last and
        # incorrectly preempt a newer request already using the model.
        with cancel_guard:
            request_generation += 1
            generation = request_generation
            if current_cancel is not None:
                current_cancel.set()

        # This CPU-only pass happens before taking the model/GPU lock.  The
        # estimate can therefore be sent as the first SSE item without adding
        # any work to the serialized transcription critical section.
        timing = await asyncio.to_thread(
            analyze_audio_timing,
            wav,
            sr,
            tempo_mode=tempo_mode,
            tempo_bpm=tempo_bpm,
            time_signature=parsed_time_signature,
        )
        with cancel_guard:
            if generation != request_generation:
                raise HTTPException(
                    status_code=409,
                    detail="transcription superseded by a newer request",
                )

        # Preempt whoever holds the lock, then wait for it. The short acquire
        # timeout re-signals each second so that even a run that started while
        # we were already waiting (another preempting request that beat us to
        # the lock) gets cancelled too — the newest request always wins.
        deadline = time.monotonic() + lock_timeout_s
        while True:
            with cancel_guard:
                if generation != request_generation:
                    raise HTTPException(
                        status_code=409,
                        detail="transcription superseded by a newer request",
                    )
                if current_cancel is not None:
                    current_cancel.set()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HTTPException(
                    status_code=503,
                    detail="server busy: another transcription is in progress",
                )
            acquired = await asyncio.to_thread(
                transcribe_lock.acquire, True, min(1.0, remaining)
            )
            if acquired:
                break
        with cancel_guard:
            if generation != request_generation:
                transcribe_lock.release()
                raise HTTPException(
                    status_code=409,
                    detail="transcription superseded by a newer request",
                )
            cancel = threading.Event()
            current_cancel = cancel

        # Release exactly once, from whichever path runs first. The generator's
        # finally covers normal completion, errors and mid-stream disconnects;
        # the StreamingResponse background task covers the case where the client
        # disconnects *before* the generator is ever iterated (so its finally
        # would never run) — which otherwise leaks the lock forever.
        release_lock = _make_release_once(transcribe_lock)

        def gen():
            try:
                events: list[NoteStartEvent | NoteEndEvent] = []
                timing_payload = json.dumps({"type": "timing", **timing})
                yield f"data: {timing_payload}\n\n"
                # batch_size=1 so each chunk's notes stream out as soon as it is
                # generated, instead of waiting for a whole batch of chunks.
                # no_eos_is_ok=True so one runaway chunk that never emits EOS only
                # warns (and keeps its notes) instead of aborting the whole stream.
                for ev in model.transcribe(
                    (wav, sr),
                    instruments=instruments or None,
                    batch_size=1,
                    no_eos_is_ok=True,
                ):
                    # A newer request preempted this run — stop generating
                    # (closing the model.transcribe generator) and release the
                    # lock via the finally, at most one chunk after the signal.
                    if cancel.is_set():
                        return
                    if isinstance(ev, ProgressEvent):
                        # Coarse chunk-completion anchor — forward it but keep it
                        # out of the note list the MIDI file is built from.
                        payload = json.dumps(
                            {
                                "type": "progress",
                                "completed": ev.completed,
                                "total": ev.total,
                            }
                        )
                        yield f"data: {payload}\n\n"
                        continue
                    events.append(ev)
                    payload = json.dumps(event_to_dict(ev))
                    yield f"data: {payload}\n\n"
                # All notes streamed — build the MIDI file in memory (reusing the
                # exact `muscriptor transcribe` logic) and send it as a final event
                # with the bytes base64-encoded.
                if cancel.is_set():
                    return
                signature = timing["time_signature"]
                midi_bytes = model.events_to_midi_bytes(
                    iter(events),
                    tempo_bpm=timing["effective_bpm"],
                    tempo_map=timing["tempo_map"],
                    time_signature=(
                        signature["numerator"],
                        signature["denominator"],
                    ),
                    first_bar_time=timing["first_bar_time"],
                    downbeat_times=timing["downbeat_times"],
                )
                midi_b64 = base64.b64encode(midi_bytes).decode("ascii")
                payload = json.dumps({"type": "midi", "data": midi_b64})
                yield f"data: {payload}\n\n"
            finally:
                release_lock()

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            background=BackgroundTask(release_lock),
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/render-midi")
    async def render_midi(payload: RenderMidiPayload) -> Response:
        """Regenerate MIDI from already-streamed notes and edited timing.

        This endpoint is stateless and never runs transcription.  A raw MIDI
        response lets the browser use it directly as a Blob for playback or a
        download without an extra base64 copy.
        """
        try:
            events, duration = _render_events(payload)
            _validate_render_timing(payload.timing, duration)
            signature = (
                payload.timing.time_signature.numerator,
                payload.timing.time_signature.denominator,
            )
            tempo_map = [
                {"time": point.time, "bpm": point.bpm}
                for point in payload.timing.tempo_map
            ]
            midi_bytes = model.events_to_midi_bytes(
                iter(events),
                tempo_bpm=payload.timing.bpm,
                tempo_map=(tempo_map if payload.timing.tempo_mode == "map" else None),
                time_signature=signature,
                first_bar_time=payload.timing.first_bar_time,
                # Beat/downbeat detections are observations from the original
                # estimate.  Once BPM, meter, or the anchor is edited they may
                # be stale, so regenerated MIDI writes only the effective bar
                # anchor instead of reusing those old absolute-second markers.
                downbeat_times=None,
                quantize=payload.timing.quantize,
                quantize_strength=payload.timing.quantize_strength,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=midi_bytes,
            media_type="audio/midi",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": 'attachment; filename="transcription.mid"',
            },
        )

    @app.post("/auralize")
    async def auralize(
        midi: Annotated[UploadFile, File()],
        audio: Annotated[UploadFile | None, File()] = None,
        mode: Annotated[str, Form()] = "mix",
    ):
        """Render a transcription as WAV.

        mode="mix": stereo, original audio (L) + FluidSynth synthesis (R);
        requires the `audio` upload. mode="synth": mono, just the synthesis.
        """
        from muscriptor.utils.auralization import auralize as do_auralize
        from muscriptor.utils.auralization import synthesize

        if mode not in ("mix", "synth"):
            raise HTTPException(status_code=400, detail=f"unknown mode: {mode!r}")
        if mode == "mix" and audio is None:
            raise HTTPException(
                status_code=400, detail="mode='mix' requires an audio file"
            )

        midi_data = await midi.read()
        tmp_paths: list[str] = []

        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp_midi:
            tmp_midi.write(midi_data)
            midi_tmp = tmp_midi.name
            tmp_paths.append(midi_tmp)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
            out_tmp = tmp_out.name
            tmp_paths.append(out_tmp)

        try:
            if mode == "synth":
                synthesize(midi_path=midi_tmp, output_path=out_tmp)
            else:
                audio_data = await audio.read()
                suffix = Path(audio.filename or "audio.wav").suffix.lower() or ".wav"
                with tempfile.NamedTemporaryFile(
                    suffix=suffix, delete=False
                ) as tmp_audio:
                    tmp_audio.write(audio_data)
                    tmp_paths.append(tmp_audio.name)
                do_auralize(
                    midi_path=midi_tmp,
                    original_audio_path=tmp_audio.name,
                    output_path=out_tmp,
                )
            with open(out_tmp, "rb") as f:
                wav_bytes = f.read()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            for p in tmp_paths:
                if os.path.exists(p):
                    os.unlink(p)

        return Response(content=wav_bytes, media_type="audio/wav")

    if web_dir is not None:
        web_path = Path(web_dir)
        if web_path.is_dir():
            app.mount("/", StaticFiles(directory=web_path, html=True), name="web")

    return app
