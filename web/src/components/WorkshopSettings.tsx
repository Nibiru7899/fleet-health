import { useEffect, useId, useState } from "react";
import type { Plan, PlanSettings } from "../api";
import { fmt1, fmtInt } from "../model";

export const DEFAULT_SETTINGS: PlanSettings = {
  visitCost: 7,
  breakdownCost: 500,
  mode: "trucks",
  k: 100,
  hours: 800,
  hoursEarly: 4,
  hoursLate: 8,
};

interface FieldProps {
  label: string;
  hint: string;
  unit: string;
  value: number;
  min: number;
  max: number;
  onCommit: (v: number) => void;
}

/** A number field that lets the planner type freely and commits only valid values. */
function Field({ label, hint, unit, value, min, max, onCommit }: FieldProps) {
  const id = useId();
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const v = Number(text);
  const valid = text.trim() !== "" && Number.isFinite(v) && v >= min && v <= max;
  return (
    <div className={`field${valid ? "" : " invalid"}`}>
      <label htmlFor={id}>{label}</label>
      <div className="field-input">
        <input id={id} type="number" inputMode="decimal" min={min} max={max} value={text}
          aria-describedby={`${id}-hint`} aria-invalid={!valid}
          onChange={(e) => {
            setText(e.target.value);
            const n = Number(e.target.value);
            if (e.target.value.trim() !== "" && Number.isFinite(n) && n >= min && n <= max) onCommit(n);
          }}
          onBlur={() => setText(String(value))} />
        <span className="unit">{unit}</span>
      </div>
      <span className="field-hint" id={`${id}-hint`}>{valid ? hint : `Enter ${fmtInt(min)} to ${fmtInt(max)}`}</span>
    </div>
  );
}

interface Props {
  settings: PlanSettings;
  plan: Plan | null;
  onChange: (s: PlanSettings) => void;
}

/** The planner's own prices and capacity. Everything on the board is recomputed from these. */
export function WorkshopSettings({ settings: s, plan, onChange }: Props) {
  const set = (patch: Partial<PlanSettings>) => onChange({ ...s, ...patch });
  const isDefault = (Object.keys(DEFAULT_SETTINGS) as (keyof PlanSettings)[]).every((key) => s[key] === DEFAULT_SETTINGS[key]);
  const ratio = s.breakdownCost / Math.max(s.visitCost, 0.01);

  return (
    <section className="settings" aria-labelledby="settings-title">
      <div className="settings-head">
        <h2 id="settings-title">Your workshop's numbers</h2>
        <p>
          The plan depends on what a visit and a breakdown cost you. The defaults are this project's assumptions; put in
          yours and every rank, action and total below is recomputed.
        </p>
        {!isDefault && (
          <button type="button" className="reset" onClick={() => onChange({ ...DEFAULT_SETTINGS })}>Reset to the defaults</button>
        )}
      </div>

      <div className="settings-grid">
        <fieldset className="group">
          <legend>Prices</legend>
          <Field label="Visit that was not needed" hint="Servicing a truck that would not have failed" unit="cost"
            value={s.visitCost} min={0} max={100000} onCommit={(v) => set({ visitCost: v })} />
          <Field label="Breakdown on the road" hint="Missing a truck that fails within 6 steps" unit="cost"
            value={s.breakdownCost} min={1} max={1000000} onCommit={(v) => set({ breakdownCost: v })} />
        </fieldset>

        <fieldset className="group">
          <legend>Capacity</legend>
          <div className="segmented" role="radiogroup" aria-label="Plan capacity by">
            {(["trucks", "hours"] as const).map((m) => (
              <button key={m} type="button" role="radio" aria-checked={s.mode === m}
                className={s.mode === m ? "on" : ""} onClick={() => set({ mode: m })}>
                {m === "trucks" ? "Number of trucks" : "Workshop hours"}
              </button>
            ))}
          </div>
          {s.mode === "hours" ? (
            <div className="field-row">
              <Field label="Early-warning check" hint="Acting on 12 to 48 steps" unit="h"
                value={s.hoursEarly} min={0.5} max={200} onCommit={(v) => set({ hoursEarly: v })} />
              <Field label="Near-failure repair" hint="Acting on 0 to 12 steps" unit="h"
                value={s.hoursLate} min={0.5} max={200} onCommit={(v) => set({ hoursLate: v })} />
            </div>
          ) : (
            <p className="group-note">Each truck takes one slot. Set the number of slots with the control at the top.</p>
          )}
        </fieldset>

        <div className="verdict" aria-live="polite">
          {plan ? (
            <>
              <p className="verdict-main">
                Call a truck in once its risk of failing within 6 steps passes{" "}
                <strong className="num">{fmt1(plan.break_even_risk * 100)}%</strong>.
              </p>
              <p>
                A breakdown costs <span className="num">{fmt1(ratio)}</span>× a wasted visit.{" "}
                <span className="num">{fmtInt(plan.worth_servicing)}</span> trucks are worth bringing in at these prices;
                {" "}the plan takes <strong className="num">{fmtInt(plan.totals.trucks)}</strong>
                {s.mode === "hours" && <> using <span className="num">{fmtInt(plan.totals.hours)}</span> of {fmtInt(s.hours)} hours</>}.
              </p>
              {s.mode === "trucks" && plan.totals.trucks < s.k && (
                <p className="verdict-warn">
                  Only {fmtInt(plan.totals.trucks)} of your {fmtInt(s.k)} slots are worth filling: every other truck is
                  expected to cost more in visits than it saves in breakdowns.
                </p>
              )}
            </>
          ) : (
            <p className="loading-line">Planning…</p>
          )}
        </div>
      </div>
    </section>
  );
}
