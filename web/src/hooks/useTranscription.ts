import { useCallback, useEffect, useRef, type Dispatch, type RefObject, type SetStateAction } from "react";
import { streamTranscribe, TranscribeError } from "../sse";
import type { AudioEngine } from "../audio";
import type { ProgressEstimator } from "../progress";
import { PianoRoll, type RollNote } from "../pianoroll";
import {
  normalizeTimingAnalysis,
  type TimingAnalysis,
  type TimingSettings,
  type TranscriptionTimingRequest,
} from "../timing";

export type StartEvent = {
  type: "start";
  pitch: number;
  start_time: number;
  index: number;
  instrument: string;
};
export type EndEvent = {
  type: "end";
  end_time: number;
  start_event_index: number;
};
type MidiEvent = {
  type: "midi";
  data: string; // base64-encoded .mid file
};
type ProgressMsg = {
  type: "progress";
  completed: number; // chunks transcribed so far
  total: number; // total chunks
};
type QueueMsg = { type: "queued"; position: number };
type StartedMsg = { type: "started" };
type TimingMsg = { type: "timing" } & Record<string, unknown>;
type StreamedEvent =
  | StartEvent
  | EndEvent
  | MidiEvent
  | ProgressMsg
  | QueueMsg
  | StartedMsg
  | TimingMsg;

async function responseError(resp: Response): Promise<string> {
  const text = await resp.text();
  try {
    const parsed = JSON.parse(text) as { detail?: unknown };
    if (typeof parsed.detail === "string") return parsed.detail;
    if (Array.isArray(parsed.detail)) {
      const messages = parsed.detail.flatMap((item) => {
        if (item !== null && typeof item === "object") {
          const message = (item as Record<string, unknown>).msg;
          if (typeof message === "string") return [message];
        }
        return [];
      });
      if (messages.length > 0) return messages.join("; ");
    }
  } catch {
    // Keep the raw body below when it isn't JSON.
  }
  return text || `server returned ${resp.status}`;
}

async function midiBlobFromResponse(resp: Response): Promise<Blob> {
  const contentType = resp.headers.get("content-type") ?? "";
  if (contentType.includes("json")) {
    const body = (await resp.json()) as unknown;
    const data =
      typeof body === "string"
        ? body
        : body !== null && typeof body === "object"
          ? ((body as Record<string, unknown>).data ?? (body as Record<string, unknown>).midi)
          : undefined;
    if (typeof data !== "string") throw new Error("The MIDI renderer returned no MIDI data.");
    const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    return new Blob([bytes], { type: "audio/midi" });
  }
  return resp.blob();
}

export type AppState = "idle" | "transcribing" | "done" | "error";

export interface TranscriptionDeps {
  audio: AudioEngine;
  /** Holds the PianoRoll once the canvas has mounted (may be null very early). */
  rollRef: RefObject<PianoRoll | null>;
  /** Conditioning instruments selected in the UI, read at submit time. */
  getConditioning: () => string[];
  /** Smooths chunk-completion anchors into a live progress fraction + ETA. */
  progress: ProgressEstimator;
  /** One-based FIFO waiting position; null once this job starts. */
  setQueuePosition: (position: number | null) => void;
  /** Called when a (non-superseded) transcription fails, so the UI can recover.
   *  `message` is a user-facing explanation (server-sent when available). */
  onError: (message: string) => void;
  setAppState: (s: AppState) => void;
  /** Detected-instrument names, in first-seen order. */
  setInstruments: Dispatch<SetStateAction<string[]>>;
  /** Object URL of the assembled MIDI file, or null to disable download. */
  setMidiUrl: (url: string | null) => void;
  /** Raw MIDI blob, re-uploaded to /auralize for the mix download. */
  setMidiBlob: (blob: Blob | null) => void;
  /** Source audio file, re-uploaded to /auralize alongside the MIDI. */
  setCurrentFile: (file: File | null) => void;
  /** Effective and estimated timing metadata emitted before the note stream. */
  onTiming: (analysis: TimingAnalysis | null) => void;
  setUserScrolled: (v: boolean) => void;
  /** Mutated so the download anchor can name the saved file. */
  midiFilenameRef: RefObject<string>;
}

/**
 * Returns a `transcribe(file)` function that streams the `/transcribe` SSE feed
 * into the piano roll + audio engine. Ported from the original imperative
 * `main.ts`; React state is touched only for low-frequency UI (status, detected
 * instruments, download URL) — notes themselves stay inside the two classes.
 */
export function useTranscription(deps: TranscriptionDeps) {
  const {
    audio,
    rollRef,
    getConditioning,
    progress,
    setQueuePosition,
    onError,
    setAppState,
    setInstruments,
    setMidiUrl,
    setMidiBlob,
    setCurrentFile,
    onTiming,
    setUserScrolled,
    midiFilenameRef,
  } = deps;

  // Names already surfaced in the instrument list this run.
  const knownRef = useRef(new Set<string>());
  // Provisional notes awaiting their matching `end` event, keyed by start index.
  const openNotesRef = useRef(new Map<number, { startNote: RollNote; raw: StartEvent }>());
  // Canonical, fully paired note events in absolute audio seconds. Timing
  // edits post this list to /render-midi and never rerun transcription.
  // Quantization changes the rendered MIDI only; metadata edits never stretch
  // the original-second browser playback.
  const completedEventsRef = useRef<Array<StartEvent | EndEvent>>([]);
  // Current MIDI object URL, kept so we can revoke it before creating a new one.
  const midiUrlRef = useRef<string | null>(null);
  // The in-flight transcription, if any. Starting a new one aborts this so its
  // (now stale) SSE stream stops feeding notes into the freshly-reset UI/audio.
  const activeRef = useRef<AbortController | null>(null);
  // A timing edit supersedes any older MIDI render. Both abort and a revision
  // check are used so a late response can never replace the newest object URL.
  const renderRef = useRef<{ controller: AbortController; revision: number } | null>(null);
  const renderRevisionRef = useRef(0);

  const cancelMidiRender = useCallback(() => {
    renderRevisionRef.current++;
    renderRef.current?.controller.abort();
    renderRef.current = null;
  }, []);

  function addInstrument(name: string) {
    if (knownRef.current.has(name)) return;
    knownRef.current.add(name);
    setInstruments((prev) => [...prev, name]);
  }

  function reset() {
    rollRef.current?.clear();
    knownRef.current.clear();
    setInstruments([]);
    openNotesRef.current.clear();
    completedEventsRef.current = [];
    audio.reset();
    setUserScrolled(false);
  }

  function clearMidi() {
    if (midiUrlRef.current !== null) {
      URL.revokeObjectURL(midiUrlRef.current);
      midiUrlRef.current = null;
    }
    setMidiUrl(null);
    setMidiBlob(null);
  }

  const setMidiBlobValue = useCallback((source: Blob) => {
    const blob = new Blob([source], { type: "audio/midi" });
    if (midiUrlRef.current !== null) URL.revokeObjectURL(midiUrlRef.current);
    const url = URL.createObjectURL(blob);
    midiUrlRef.current = url;
    setMidiUrl(url);
    setMidiBlob(blob);
  }, [setMidiBlob, setMidiUrl]);

  const setMidi = useCallback((base64: string) => {
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    setMidiBlobValue(new Blob([bytes]));
  }, [setMidiBlobValue]);

  function onEvent(ev: StartEvent | EndEvent) {
    const roll = rollRef.current;
    if (ev.type === "start") {
      addInstrument(ev.instrument);
      // Provisional end = start (will be patched on the matching end event).
      const note: RollNote = {
        pitch: ev.pitch,
        start: ev.start_time,
        end: ev.start_time,
        instrument: ev.instrument,
      };
      roll?.addNote(note);
      openNotesRef.current.set(ev.index, { startNote: note, raw: ev });
    } else {
      const open = openNotesRef.current.get(ev.start_event_index);
      if (!open) return;
      completedEventsRef.current.push(open.raw, ev);
      open.startNote.end = ev.end_time;
      // Finalize geometry in the roll too — it stamps the reveal time and
      // restacks any overlapping same-pitch notes. (The line above keeps `end`
      // correct for audio scheduling even if the canvas hasn't mounted yet.)
      roll?.setNoteEnd(open.startNote, ev.end_time);
      openNotesRef.current.delete(ev.start_event_index);
      audio.scheduleNote({
        instrument: open.startNote.instrument,
        pitch: open.startNote.pitch,
        start: open.startNote.start,
        end: open.startNote.end,
      });
    }
  }

  /** Regenerate export metadata/quantization from the retained note events. */
  const renderMidi = useCallback(async (timing: TimingSettings): Promise<void> => {
    renderRef.current?.controller.abort();
    const controller = new AbortController();
    const revision = ++renderRevisionRef.current;
    renderRef.current = { controller, revision };
    const events = completedEventsRef.current.map((event) => ({ ...event }));
    const tempoMap =
      timing.tempoMode === "map"
        ? timing.tempoMap.map((point) => ({ time: point.timeSeconds, bpm: point.bpm }))
        : [];
    if (timing.tempoMode === "map" && tempoMap.length === 0) {
      tempoMap.push({ time: 0, bpm: timing.bpm });
    }

    try {
      const resp = await fetch("/render-midi", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          events,
          timing: {
            tempo_mode: timing.tempoMode,
            bpm: timing.bpm,
            duration: timing.durationSeconds,
            tempo_map: tempoMap,
            time_signature: {
              numerator: timing.numerator,
              denominator: timing.denominator,
            },
            first_bar_time: timing.firstBarTime,
            quantize: timing.quantize,
            quantize_strength: timing.quantizeStrength,
          },
        }),
      });
      if (!resp.ok) throw new Error(await responseError(resp));
      const blob = await midiBlobFromResponse(resp);
      const current = renderRef.current;
      if (
        controller.signal.aborted ||
        current?.controller !== controller ||
        current.revision !== revision
      ) {
        return;
      }
      setMidiBlobValue(blob);
    } finally {
      if (renderRef.current?.controller === controller) renderRef.current = null;
    }
  }, [setMidiBlobValue]);

  async function transcribe(file: File, timing: TranscriptionTimingRequest) {
    // Remember the source audio so the mix download can re-upload it.
    setCurrentFile(file);
    // Cancel any previous run before resetting state for this one.
    activeRef.current?.abort();
    cancelMidiRender();
    const controller = new AbortController();
    activeRef.current = controller;
    // True once a *newer* transcription has superseded this one.
    const isStale = () => activeRef.current !== controller;

    reset();
    clearMidi();
    onTiming(null);
    progress.reset();
    setQueuePosition(null);
    midiFilenameRef.current = file.name.replace(/\.[^/.]+$/, "") + ".mid";
    setAppState("transcribing");
    // Resume the AudioContext now, while we still have the user-gesture
    // activation from the drop / file-pick. Without this, calling play()
    // later — even from a click — sometimes can't unlock the context.
    audio.unlock().catch(() => {});
    // Decode the WAV in parallel with the transcription so it's ready by the
    // time the user hits play.
    audio.loadWav(file).catch(() => {});
    let maxEnd = 0;
    try {
      const cond = getConditioning();
      const extra: Record<string, string | string[]> = {
        tempo_mode: timing.tempoMode,
        time_signature: timing.timeSignature,
      };
      if (timing.tempoMode === "manual") extra.tempo_bpm = String(timing.tempoBpm);
      if (cond.length > 0) extra.instruments = cond;
      for await (const raw of streamTranscribe(
        "/transcribe",
        file,
        extra,
        controller.signal,
      )) {
        // A newer upload took over while we were awaiting — drop this event so
        // it can't repopulate the piano roll / re-schedule old notes.
        if (isStale()) return;
        const ev = raw as StreamedEvent;
        if (ev.type === "queued") {
          setQueuePosition(ev.position);
          continue;
        }
        if (ev.type === "started") {
          setQueuePosition(null);
          progress.reset();
          continue;
        }
        if (ev.type === "midi") {
          // Final event: the assembled MIDI file. Enables the download button.
          setMidi(ev.data);
          continue;
        }
        if (ev.type === "progress") {
          // Coarse chunk anchor — the estimator smooths it into the live bar.
          progress.onAnchor(ev.completed, ev.total, performance.now());
          continue;
        }
        if (ev.type === "timing") {
          const analysis = normalizeTimingAnalysis(ev);
          if (analysis !== null) onTiming(analysis);
          continue;
        }
        if (ev.type === "start" || ev.type === "end") {
          onEvent(ev);
          if (ev.type === "end" && ev.end_time > maxEnd) maxEnd = ev.end_time;
        }
      }
      if (isStale()) return;
      // Stop the transport ~0.3 s after the last note ends.
      if (maxEnd > 0) audio.scheduleStop(maxEnd + 0.3);
      setAppState("done");
      setQueuePosition(null);
    } catch (e) {
      // An abort (from being superseded) surfaces here as an error — ignore it
      // so it can't clobber the newer run.
      if (isStale() || controller.signal.aborted) return;
      setAppState("error");
      setQueuePosition(null);
      // Prefer the server's explanation (e.g. an undecodable file) over a
      // generic message; fall back when the failure was a network error or
      // the server gave no detail.
      const message =
        e instanceof TranscribeError && e.userMessage
          ? e.userMessage
          : "The muscriptor server is temporarily unavailable. Please try again later.";
      onError(message);
    } finally {
      if (activeRef.current === controller) activeRef.current = null;
    }
  }

  /** Abort the in-flight transcription (if any) without starting a new one.
   *  Call when the user leaves the transcribe screen, so the stale stream
   *  stops feeding notes into the audio engine — and so the server hears the
   *  disconnect while the user is still picking the next file. */
  function abort() {
    activeRef.current?.abort();
    activeRef.current = null;
    cancelMidiRender();
    clearMidi();
  }

  useEffect(() => {
    return () => {
      activeRef.current?.abort();
      renderRef.current?.controller.abort();
      if (midiUrlRef.current !== null) URL.revokeObjectURL(midiUrlRef.current);
    };
  }, []);

  return { transcribe, abort, renderMidi, cancelMidiRender };
}
