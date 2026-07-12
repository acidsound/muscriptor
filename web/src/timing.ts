export type TempoInputMode = "auto" | "manual";
export type TempoMode = "constant" | "map";
export type QuantizeResolution = "off" | "1/8" | "1/16" | "1/32";

export interface TranscriptionTimingRequest {
  tempoMode: TempoInputMode;
  tempoBpm: number;
  timeSignature: "auto" | `${number}/${number}`;
}

export interface TempoMapPoint {
  /** Absolute audio time in seconds. */
  timeSeconds: number;
  bpm: number;
}

export interface TimingAnalysis {
  effectiveBpm: number;
  estimatedBpm: number;
  rawPulseBpm: number | null;
  octaveAdjustment: number;
  tempoConfidence: number | null;
  beats: number[];
  downbeats: number[];
  firstBarTime: number;
  numerator: number;
  denominator: number;
  tempoMap: TempoMapPoint[];
  estimatedNumerator: number;
  estimatedDenominator: number;
  estimatedTempoMap: TempoMapPoint[];
  durationSeconds: number;
}

export interface TimingSettings {
  tempoMode: TempoMode;
  bpm: number;
  tempoMap: TempoMapPoint[];
  numerator: number;
  denominator: number;
  firstBarTime: number;
  quantize: QuantizeResolution;
  /** Quantization amount in [0, 1]. */
  quantizeStrength: number;
  /** Source-audio horizon, including silence after the final note. */
  durationSeconds: number;
}

export const DEFAULT_TRANSCRIPTION_TIMING: TranscriptionTimingRequest = {
  tempoMode: "auto",
  tempoBpm: 120,
  timeSignature: "auto",
};

function firstFinite(...values: unknown[]): number | undefined {
  for (const value of values) {
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return undefined;
}

function numberArray(value: unknown): number[] {
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is number => typeof item === "number" && Number.isFinite(item));
}

function tempoMap(value: unknown): TempoMapPoint[] {
  if (!Array.isArray(value)) return [];
  const result: TempoMapPoint[] = [];
  for (const item of value) {
    if (item === null || typeof item !== "object") return [];
    const point = item as Record<string, unknown>;
    const timeSeconds = firstFinite(point.time, point.time_seconds);
    const bpm = firstFinite(point.bpm, point.tempo_bpm);
    if (
      timeSeconds === undefined ||
      timeSeconds < 0 ||
      bpm === undefined ||
      bpm <= 0 ||
      (result.length > 0 && timeSeconds <= result[result.length - 1].timeSeconds)
    ) {
      return [];
    }
    result.push({ timeSeconds, bpm });
  }
  return result;
}

function timeSignature(value: unknown, fallbackNumerator = 4, fallbackDenominator = 4) {
  const signature =
    value !== null && typeof value === "object" ? (value as Record<string, unknown>) : {};
  const numerator = Math.round(firstFinite(signature.numerator) ?? fallbackNumerator);
  const denominator = Math.round(firstFinite(signature.denominator) ?? fallbackDenominator);
  return {
    numerator: numerator > 0 ? numerator : fallbackNumerator,
    denominator: denominator > 0 ? denominator : fallbackDenominator,
  };
}

/**
 * Accept the timing SSE event with a little field-name tolerance. This keeps
 * the UI compatible with both snake_case JSON and a camelCase test fixture.
 */
export function normalizeTimingAnalysis(raw: unknown): TimingAnalysis | null {
  if (raw === null || typeof raw !== "object") return null;
  const value = raw as Record<string, unknown>;
  const estimatedBpm = firstFinite(
    value.estimated_bpm,
    value.estimatedBpm,
    value.bpm,
    value.tempo_bpm,
  );
  const effectiveBpm = firstFinite(
    value.effective_bpm,
    value.effectiveBpm,
    value.bpm,
    value.tempo_bpm,
    estimatedBpm,
  );
  if (effectiveBpm === undefined || effectiveBpm <= 0) return null;

  const beats = numberArray(value.beat_times ?? value.beats);
  const downbeats = numberArray(value.downbeat_times ?? value.downbeats);
  const confidence = firstFinite(value.confidence, value.tempo_confidence);
  const rawPulseBpm = firstFinite(value.raw_pulse_bpm, value.rawPulseBpm);
  const octaveAdjustment = firstFinite(
    value.octave_adjustment,
    value.octaveAdjustment,
    1,
  )!;
  const effectiveSignature = timeSignature(value.time_signature);
  const numerator = Math.max(
    1,
    Math.round(firstFinite(value.numerator, value.time_signature_numerator) ?? effectiveSignature.numerator),
  );
  const denominator = Math.max(
    1,
    Math.round(
      firstFinite(value.denominator, value.time_signature_denominator) ?? effectiveSignature.denominator,
    ),
  );
  const estimatedSignature = timeSignature(value.estimated_time_signature, numerator, denominator);
  const firstBarTime = firstFinite(
    value.first_bar_time,
    value.firstBarTime,
    downbeats[0],
    beats[0],
    0,
  )!;

  return {
    effectiveBpm,
    estimatedBpm: estimatedBpm ?? effectiveBpm,
    rawPulseBpm: rawPulseBpm ?? null,
    octaveAdjustment,
    tempoConfidence: confidence ?? null,
    beats,
    downbeats,
    firstBarTime,
    numerator,
    denominator,
    tempoMap: tempoMap(value.tempo_map ?? value.tempoMap),
    estimatedNumerator: estimatedSignature.numerator,
    estimatedDenominator: estimatedSignature.denominator,
    estimatedTempoMap: tempoMap(value.estimated_tempo_map),
    durationSeconds: Math.max(0, firstFinite(value.duration, value.duration_seconds) ?? 0),
  };
}

export function settingsFromAnalysis(
  analysis: TimingAnalysis,
  source: "effective" | "estimate" = "effective",
): TimingSettings {
  const useEstimate = source === "estimate";
  const tempoMap = useEstimate ? analysis.estimatedTempoMap : analysis.tempoMap;
  return {
    tempoMode: tempoMap.length > 1 ? "map" : "constant",
    bpm: useEstimate ? analysis.estimatedBpm : analysis.effectiveBpm,
    tempoMap,
    numerator: useEstimate ? analysis.estimatedNumerator : analysis.numerator,
    denominator: useEstimate ? analysis.estimatedDenominator : analysis.denominator,
    firstBarTime: analysis.firstBarTime,
    quantize: "off",
    quantizeStrength: 1,
    durationSeconds: analysis.durationSeconds,
  };
}

export function sameTimingGrid(a: TimingSettings, b: TimingSettings): boolean {
  return (
    a.tempoMode === b.tempoMode &&
    a.bpm === b.bpm &&
    a.numerator === b.numerator &&
    a.denominator === b.denominator &&
    a.firstBarTime === b.firstBarTime &&
    a.tempoMap.length === b.tempoMap.length &&
    a.tempoMap.every(
      (point, index) =>
        point.timeSeconds === b.tempoMap[index].timeSeconds && point.bpm === b.tempoMap[index].bpm,
    )
  );
}
