import type { Truck } from "../api";
import { CLASS_WINDOW, fmtPct } from "../model";

/** One bar per truck: how its failure risk splits across the four urgent windows (most urgent first). */
export function TimeLeftStrip({ truck }: { truck: Truck }) {
  const p = truck.probabilities;
  const parts = [
    { cls: 4, v: p.class_4 },
    { cls: 3, v: p.class_3 },
    { cls: 2, v: p.class_2 },
    { cls: 1, v: p.class_1 },
  ];
  const label = parts.map((s) => `${fmtPct(s.v)} fails in ${CLASS_WINDOW[s.cls]} steps`).join(", ");
  return (
    <div className="strip" role="img" aria-label={label}>
      {parts.map((s) => (
        <span key={s.cls} className={`seg c${s.cls}`} style={{ width: `${s.v * 100}%` }} title={`${CLASS_WINDOW[s.cls]} steps: ${fmtPct(s.v)}`} />
      ))}
    </div>
  );
}
