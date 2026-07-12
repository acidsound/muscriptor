import clsx from "clsx";
import type { AudioEngine } from "../audio";
import {
  settingsFromAnalysis,
  type QuantizeResolution,
  type TimingAnalysis,
  type TimingSettings,
} from "../timing";

export type MidiRenderState =
  | { status: "idle" | "waiting" | "rendering" | "ready" }
  | { status: "error"; message: string };

interface TempoBarsPanelProps {
  analysis: TimingAnalysis | null;
  settings: TimingSettings | null;
  onChange: (next: TimingSettings) => void;
  audio: AudioEngine;
  transcribing: boolean;
  renderState: MidiRenderState;
}

const inputClass =
  "h-8 rounded-lg border border-line-strong bg-bg px-2 text-xs text-content outline-none focus:border-accent";

const controlClass = "m-0 flex min-w-0 flex-col gap-1 border-0 p-0";
const legendClass = "text-[11px] font-semibold leading-none text-muted";

function confidenceLabel(confidence: number | null): string {
  if (confidence === null) return "confidence unavailable";
  const percent = confidence <= 1 ? confidence * 100 : confidence;
  return `${Math.max(0, Math.min(100, percent)).toFixed(0)}% confidence`;
}

function bpmAtAnchor(settings: TimingSettings): number {
  if (settings.tempoMode !== "map" || settings.tempoMap.length === 0) return settings.bpm;
  let bpm = settings.tempoMap[0].bpm;
  for (const point of settings.tempoMap) {
    if (point.timeSeconds > settings.firstBarTime) break;
    bpm = point.bpm;
  }
  return bpm;
}

function scaleTempo(settings: TimingSettings, factor: number): TimingSettings | null {
  const bpm = settings.bpm * factor;
  const tempoMap = settings.tempoMap.map((point) => ({
    ...point,
    bpm: point.bpm * factor,
  }));
  if (bpm < 20 || bpm > 400 || tempoMap.some((point) => point.bpm < 20 || point.bpm > 400)) {
    return null;
  }
  return { ...settings, bpm, tempoMap };
}

export function TempoBarsPanel({
  analysis,
  settings,
  onChange,
  audio,
  transcribing,
  renderState,
}: TempoBarsPanelProps) {
  if (analysis === null || settings === null) {
    return (
      <section className="card col-span-full px-4 py-3" aria-labelledby="tempo-bars-heading">
        <div className="flex items-center gap-3">
          <span className="status-dot size-3 shrink-0 rounded-full bg-faint" aria-hidden="true" />
          <div>
            <h2 id="tempo-bars-heading" className="m-0 text-sm font-semibold text-content">
              Tempo &amp; bars
            </h2>
            <p className="m-0 text-xs text-muted">Analyzing tempo, beats, and downbeats…</p>
          </div>
        </div>
      </section>
    );
  }

  const update = (patch: Partial<TimingSettings>) => onChange({ ...settings, ...patch });
  const localBpm = bpmAtAnchor(settings);
  const beatSeconds = (60 / Math.max(1, localBpm)) * (4 / settings.denominator);
  const halfTempo = scaleTempo(settings, 0.5);
  const doubleTempo = scaleTempo(settings, 2);

  let renderMessage = "Timing changes regenerate exported MIDI without retranscribing notes.";
  let renderTone = "text-faint";
  if (transcribing || renderState.status === "waiting") {
    renderMessage = "The timing grid updates now; exported MIDI updates when transcription finishes.";
    renderTone = "text-muted";
  } else if (renderState.status === "rendering") {
    renderMessage = "Updating the MIDI with these timing settings…";
    renderTone = "text-muted";
  } else if (renderState.status === "ready") {
    renderMessage = "MIDI export and downloaded synth/mix use these settings.";
    renderTone = "text-ok";
  } else if (renderState.status === "error") {
    renderMessage = `MIDI update failed; the previous export is still available. ${renderState.message}`;
    renderTone = "text-red-300";
  }

  return (
    <section className="card col-span-full px-3 py-2.5" aria-labelledby="tempo-bars-heading">
      <div className="mb-2 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
        <h2 id="tempo-bars-heading" className="m-0 text-sm font-semibold text-content">
          Tempo &amp; bars
        </h2>
        <span className="rounded-full border border-accent-glow bg-accent-soft px-2 py-0.5 font-mono text-[11px] tabular-nums text-content">
          {settings.bpm.toFixed(1)} BPM
        </span>
        <span className="min-w-0 text-[11px] text-muted">
          Estimated {analysis.estimatedBpm.toFixed(1)} · {confidenceLabel(analysis.tempoConfidence)}
          {analysis.octaveAdjustment === 0.5 && analysis.rawPulseBpm !== null
            ? ` · Auto ÷2 from ${analysis.rawPulseBpm.toFixed(1)}`
            : ""}
        </span>
        <span
          className={clsx("min-w-0 flex-1 truncate text-right text-[11px]", renderTone)}
          aria-live="polite"
          title={renderMessage}
        >
          {renderMessage}
        </span>
        <button
          type="button"
          className="shrink-0 px-2.5 py-1.5 text-xs"
          onClick={() => onChange(settingsFromAnalysis(analysis, "estimate"))}
          title="Restore the automatically estimated tempo and meter"
        >
          Reset
        </button>
      </div>

      <div className="grid grid-cols-[minmax(140px,0.9fr)_minmax(190px,1.15fr)_minmax(110px,0.65fr)_minmax(270px,1.55fr)_minmax(270px,1.55fr)] items-end gap-2.5 max-[1050px]:grid-cols-2 max-[760px]:grid-cols-1">
        <fieldset className={controlClass}>
          <legend className={legendClass}>Tempo behavior</legend>
          <div className="flex h-8 gap-1">
            {(["constant", "map"] as const).map((mode) => (
              <label
                key={mode}
                className={clsx(
                  "inline-flex min-w-0 flex-1 cursor-pointer items-center justify-center gap-1 rounded-lg border px-1.5 text-xs",
                  settings.tempoMode === mode
                    ? "border-accent bg-accent-soft text-content"
                    : "border-line-strong bg-bg text-muted",
                )}
              >
                <input
                  type="radio"
                  name="tempo-behavior"
                  checked={settings.tempoMode === mode}
                  onChange={() => update({ tempoMode: mode })}
                  className="accent-accent"
                />
                {mode === "constant" ? "Constant" : "Map"}
              </label>
            ))}
          </div>
        </fieldset>

        <fieldset className={controlClass}>
          <legend className={legendClass}>Effective BPM</legend>
          <div className="flex h-8 min-w-0 items-center gap-1">
            <input
              id="effective-bpm"
              aria-label="Effective BPM"
              className={`${inputClass} min-w-0 flex-1 font-mono tabular-nums`}
              type="number"
              min="20"
              max="400"
              step="0.1"
              value={settings.bpm}
              onChange={(event) => {
                const bpm = event.currentTarget.valueAsNumber;
                if (!Number.isFinite(bpm) || bpm < 20 || bpm > 400) return;
                const ratio = bpm / settings.bpm;
                update({
                  bpm,
                  tempoMap: settings.tempoMap.map((point) => ({
                    ...point,
                    bpm: Math.max(20, Math.min(400, point.bpm * ratio)),
                  })),
                });
              }}
            />
            <button
              type="button"
              className="h-8 shrink-0 px-2"
              disabled={halfTempo === null}
              aria-label="Halve effective tempo"
              title="Halve tempo"
              onClick={() => {
                if (halfTempo !== null) onChange(halfTempo);
              }}
            >
              ÷2
            </button>
            <button
              type="button"
              className="h-8 shrink-0 px-2"
              disabled={doubleTempo === null}
              aria-label="Double effective tempo"
              title="Double tempo"
              onClick={() => {
                if (doubleTempo !== null) onChange(doubleTempo);
              }}
            >
              ×2
            </button>
          </div>
        </fieldset>

        <fieldset className={controlClass}>
          <legend className={legendClass}>Time signature</legend>
          <div className="grid h-8 grid-cols-[1fr_auto_1fr] items-center gap-1">
            <label className="sr-only" htmlFor="meter-numerator">
              Beats per bar
            </label>
            <input
              id="meter-numerator"
              className={`${inputClass} min-w-0 font-mono tabular-nums`}
              type="number"
              min="1"
              max="32"
              step="1"
              value={settings.numerator}
              onChange={(event) => {
                const numerator = event.currentTarget.valueAsNumber;
                if (Number.isInteger(numerator) && numerator > 0 && numerator <= 32) {
                  update({ numerator });
                }
              }}
            />
            <span className="text-muted" aria-hidden="true">
              /
            </span>
            <label className="sr-only" htmlFor="meter-denominator">
              Beat note value
            </label>
            <select
              id="meter-denominator"
              className={`${inputClass} min-w-0 font-mono tabular-nums`}
              value={settings.denominator}
              onChange={(event) => update({ denominator: Number(event.currentTarget.value) })}
            >
              {[2, 4, 8, 16].map((denominator) => (
                <option key={denominator} value={denominator}>
                  {denominator}
                </option>
              ))}
            </select>
          </div>
        </fieldset>

        <fieldset className={controlClass}>
          <legend className={legendClass}>Bar-grid downbeat anchor</legend>
          <div className="flex h-8 min-w-0 items-center gap-1">
            <button
              type="button"
              className="h-8 shrink-0 px-2"
              aria-label="Move downbeat anchor one beat earlier"
              title="Move one beat earlier"
              onClick={() =>
                update({ firstBarTime: Number((settings.firstBarTime - beatSeconds).toFixed(4)) })
              }
            >
              − beat
            </button>
            <label className="min-w-0 flex-1">
              <span className="sr-only">Downbeat anchor in seconds</span>
              <input
                className={`${inputClass} w-full min-w-0 font-mono tabular-nums`}
                type="number"
                step="0.01"
                value={settings.firstBarTime}
                onChange={(event) => {
                  const firstBarTime = event.currentTarget.valueAsNumber;
                  if (Number.isFinite(firstBarTime)) update({ firstBarTime });
                }}
              />
            </label>
            <button
              type="button"
              className="h-8 shrink-0 px-2"
              aria-label="Move downbeat anchor one beat later"
              title="Move one beat later"
              onClick={() =>
                update({ firstBarTime: Number((settings.firstBarTime + beatSeconds).toFixed(4)) })
              }
            >
              + beat
            </button>
            <button
              type="button"
              className="h-8 shrink-0 px-2"
              title="Set downbeat from the current playhead"
              onClick={() => update({ firstBarTime: Number(audio.seconds.toFixed(3)) })}
            >
              Playhead
            </button>
          </div>
        </fieldset>

        <fieldset className={controlClass}>
          <legend className={legendClass}>Quantize notes</legend>
          <div className="flex h-8 min-w-0 items-center gap-2">
            <select
              className={`${inputClass} min-w-0 flex-1`}
              aria-label="Quantize notes"
            value={settings.quantize}
            onChange={(event) =>
              update({ quantize: event.currentTarget.value as QuantizeResolution })
            }
          >
            <option value="off">Off</option>
            <option value="1/8">1/8 note</option>
            <option value="1/16">1/16 note</option>
            <option value="1/32">1/32 note</option>
            </select>
            <label
              className={clsx(
                "flex min-w-0 flex-[0.9] items-center gap-1.5 text-[10px] font-semibold text-muted",
                settings.quantize === "off" && "opacity-40",
              )}
            >
              <span className="w-8 shrink-0 text-right tabular-nums">
                {Math.round(settings.quantizeStrength * 100)}%
              </span>
              <input
                className="mix-slider min-w-0 flex-1"
                aria-label={`Quantize strength: ${Math.round(settings.quantizeStrength * 100)}%`}
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={settings.quantizeStrength}
                disabled={settings.quantize === "off"}
                onChange={(event) => update({ quantizeStrength: event.currentTarget.valueAsNumber })}
              />
            </label>
          </div>
        </fieldset>
      </div>
    </section>
  );
}
