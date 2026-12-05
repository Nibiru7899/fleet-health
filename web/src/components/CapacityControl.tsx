import { useId } from "react";

export const K_MIN = 10;
export const K_MAX = 500;
const STEP = 10;

interface Props {
  k: number;
  onChange: (k: number) => void;
  compact?: boolean;
}

/** The workshop capacity: a stepper for exact values and a slider for sweeping. */
export function CapacityControl({ k, onChange, compact = false }: Props) {
  const id = useId();
  const clamp = (v: number) => Math.min(K_MAX, Math.max(K_MIN, v));
  return (
    <div className={compact ? "capacity-control compact" : "capacity-control"}>
      <div className="stepper" role="group" aria-label="Workshop capacity in trucks">
        <button type="button" onClick={() => onChange(clamp(k - STEP))} disabled={k <= K_MIN} aria-label={`Ten fewer trucks`}>
          <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8h10" /></svg>
        </button>
        <input
          id={`${id}-n`}
          className="stepper-value"
          type="number"
          inputMode="numeric"
          min={K_MIN}
          max={K_MAX}
          step={1}
          value={k}
          aria-label="Trucks the workshop can take"
          onChange={(e) => {
            const v = Number(e.target.value);
            if (Number.isFinite(v)) onChange(clamp(Math.round(v)));
          }}
        />
        <button type="button" onClick={() => onChange(clamp(k + STEP))} disabled={k >= K_MAX} aria-label={`Ten more trucks`}>
          <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8h10M8 3v10" /></svg>
        </button>
      </div>
      {!compact && (
        <input
          className="slider"
          type="range"
          min={K_MIN}
          max={K_MAX}
          step={STEP}
          value={k}
          aria-label="Sweep workshop capacity"
          style={{ ["--fill" as string]: `${((k - K_MIN) / (K_MAX - K_MIN)) * 100}%` }}
          onChange={(e) => onChange(Number(e.target.value))}
        />
      )}
    </div>
  );
}
