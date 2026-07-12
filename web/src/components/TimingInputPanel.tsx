import clsx from "clsx";
import type { TranscriptionTimingRequest } from "../timing";

const TIME_SIGNATURES = ["auto", "4/4", "3/4", "6/8", "2/4", "5/4", "7/8"] as const;

interface TimingInputPanelProps {
  value: TranscriptionTimingRequest;
  onChange: (next: TranscriptionTimingRequest) => void;
}

export function TimingInputPanel({ value, onChange }: TimingInputPanelProps) {
  const invalidManualBpm =
    value.tempoMode === "manual" && (value.tempoBpm < 20 || value.tempoBpm > 400);
  const inputClass =
    "rounded-lg border border-line-strong bg-bg px-3 py-2 text-sm text-content outline-none focus:border-accent";

  return (
    <section className="card px-5 py-4" aria-labelledby="timing-input-heading">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 id="timing-input-heading" className="m-0 text-base font-semibold text-content">
            Timing
          </h2>
          <p className="m-0 mt-1 text-sm text-muted">
            Detect beats and bar lines automatically, or provide the tempo you already know.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-[minmax(0,1fr)_minmax(140px,0.55fr)] gap-4 max-[760px]:grid-cols-1">
        <fieldset className="m-0 min-w-0 border-0 p-0">
          <legend className="mb-2 text-xs font-semibold text-muted">Tempo</legend>
          <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="Tempo source">
            {(["auto", "manual"] as const).map((mode) => (
              <label
                key={mode}
                className={clsx(
                  "inline-flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-2 text-sm transition-colors",
                  value.tempoMode === mode
                    ? "border-accent bg-accent-soft text-content"
                    : "border-line-strong bg-bg text-muted",
                )}
              >
                <input
                  type="radio"
                  name="tempo-source"
                  value={mode}
                  checked={value.tempoMode === mode}
                  onChange={() => onChange({ ...value, tempoMode: mode })}
                  className="accent-accent"
                />
                {mode === "auto" ? "Estimate tempo" : "Enter tempo"}
              </label>
            ))}
          </div>

          {value.tempoMode === "manual" && (
            <label className="mt-3 flex max-w-48 items-center gap-2 text-sm text-muted">
              <span>BPM</span>
              <input
                className={clsx(inputClass, "min-w-0 w-full font-mono tabular-nums")}
                type="number"
                min="20"
                max="400"
                step="0.1"
                value={value.tempoBpm}
                aria-invalid={invalidManualBpm}
                onChange={(event) => {
                  const bpm = event.currentTarget.valueAsNumber;
                  if (Number.isFinite(bpm)) onChange({ ...value, tempoBpm: bpm });
                }}
                aria-describedby="manual-tempo-note"
              />
            </label>
          )}
          <p id="manual-tempo-note" className="m-0 mt-2 text-xs text-faint">
            {invalidManualBpm
              ? "Enter a tempo from 20 to 400 BPM."
              : "Beat and downbeat analysis still runs when BPM is entered manually."}
          </p>
        </fieldset>

        <label className="flex min-w-0 flex-col gap-2 text-xs font-semibold text-muted">
          Time signature
          <select
            className={inputClass}
            value={value.timeSignature}
            onChange={(event) =>
              onChange({
                ...value,
                timeSignature: event.currentTarget.value as TranscriptionTimingRequest["timeSignature"],
              })
            }
          >
            {TIME_SIGNATURES.map((signature) => (
              <option key={signature} value={signature}>
                {signature === "auto" ? "Auto-detect" : signature}
              </option>
            ))}
          </select>
        </label>
      </div>
    </section>
  );
}
