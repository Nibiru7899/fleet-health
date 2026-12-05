import { useId } from "react";

export const K_MIN = 10;
export const K_MAX = 500;
const STEP = 10;

interface Props {
  k: number;
  onChange: (k: number) => void;
  compact?: boolean;
  /** Defaults: trucks, 10 to 500 in steps of 10. */
  min?: number;
  max?: number;
  step?: number;
  unit?: string;
}

/** The workshop capacity: a stepper for exact values and a slider for sweeping. */
export function CapacityControl({ k, onChange, compact = false, min = K_MIN, max = K_MAX, step = STEP, unit = "trucks" }: Props) {
  const id = useId();
  const clamp = (v: number) => Math.min(max, Math.max(min, v));
  return (
    <div className={compact ? "capacity-control compact" : "capacity-control"}>
      <div className="stepper" role="group" aria-label={`Workshop capacity in ${unit}`}>
        <button type="button" onClick={() => onChange(clamp(k - step))} disabled={k <= min} aria-label={`${step} fewer ${unit}`}>
          <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8h10" /></svg>
        </button>
        <input
          id={`${id}-n`}
          className="stepper-value"
          type="number"
          inputMode="numeric"
          min={min}
          max={max}
          step={1}
          value={k}
          aria-label={`Workshop capacity in ${unit}`}
          onChange={(e) => {
            const v = Number(e.target.value);
            if (Number.isFinite(v)) onChange(clamp(Math.round(v)));
          }}
        />
        <button type="button" onClick={() => onChange(clamp(k + step))} disabled={k >= max} aria-label={`${step} more ${unit}`}>
          <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8h10M8 3v10" /></svg>
        </button>
      </div>
      {!compact && (
        <input
          className="slider"
          type="range"
          min={min}
          max={max}
          step={step}
          value={k}
          aria-label={`Sweep workshop capacity in ${unit}`}
          style={{ ["--fill" as string]: `${((k - min) / (max - min)) * 100}%` }}
          onChange={(e) => onChange(Number(e.target.value))}
        />
      )}
    </div>
  );
}
