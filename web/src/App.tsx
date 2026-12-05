import { useEffect, useMemo, useState } from "react";
import { flushSync } from "react-dom";
import { fetchHealth, fetchPlan, fetchRanking, fetchSummary, type Health, type Plan, type PlanSettings, type Summary, type Truck } from "./api";
import { Board } from "./components/Board";
import { CapacityControl } from "./components/CapacityControl";
import { Evidence } from "./components/Evidence";
import { Method } from "./components/Method";
import { DEFAULT_SETTINGS, WorkshopSettings } from "./components/WorkshopSettings";
import { fmt1, fmtInt, rerank } from "./model";

type Load = { state: "loading" } | { state: "error"; message: string } | { state: "ready"; trucks: Truck[]; summary: Summary; health: Health };

const URL_KEYS: Record<keyof PlanSettings, string> = {
  visitCost: "visit", breakdownCost: "breakdown", mode: "by", k: "k", hours: "hours", hoursEarly: "check", hoursLate: "repair",
};

/** Settings from the address bar, so a plan can be bookmarked or sent to someone. */
function settingsFromUrl(): PlanSettings {
  const q = new URLSearchParams(window.location.search);
  const s = { ...DEFAULT_SETTINGS };
  for (const [key, param] of Object.entries(URL_KEYS) as [keyof PlanSettings, string][]) {
    const raw = q.get(param);
    if (raw === null) continue;
    if (key === "mode") { if (raw === "hours" || raw === "trucks") s.mode = raw; continue; }
    const n = Number(raw);
    if (Number.isFinite(n) && n >= 0) (s[key] as number) = n;
  }
  return s;
}

function settingsToUrl(s: PlanSettings) {
  const q = new URLSearchParams();
  for (const [key, param] of Object.entries(URL_KEYS) as [keyof PlanSettings, string][]) {
    if (s[key] !== DEFAULT_SETTINGS[key]) q.set(param, String(s[key]));
  }
  const search = q.toString();
  window.history.replaceState(null, "", `${window.location.pathname}${search ? `?${search}` : ""}${window.location.hash}`);
}

/** Planner settings; capacity changes move the line with a view transition where supported. */
function useSettings(): [PlanSettings, (s: PlanSettings) => void] {
  const [s, setS] = useState<PlanSettings>(settingsFromUrl);
  const change = (next: PlanSettings) => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!document.startViewTransition || reduce) return setS(next);
    document.startViewTransition(() => flushSync(() => setS(next)));
  };
  useEffect(() => settingsToUrl(s), [s]);
  return [s, change];
}

/** The plan for the current settings, refetched (debounced) whenever they change. */
function usePlan(s: PlanSettings): { plan: Plan | null; error: string | null } {
  const [plan, setPlan] = useState<Plan | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      fetchPlan(s, ctrl.signal)
        .then((p) => { setPlan(p); setError(null); })
        .catch((e: Error) => { if (e.name !== "AbortError") setError(e.message); });
    }, 120);
    return () => { window.clearTimeout(timer); ctrl.abort(); };
  }, [s]);
  return { plan, error };
}

export default function App() {
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const [settings, setSettings] = useSettings();
  const { plan, error: planError } = usePlan(settings);
  const hoursMode = settings.mode === "hours";
  const capValue = hoursMode ? settings.hours : settings.k;
  const setCap = (v: number) => setSettings(hoursMode ? { ...settings, hours: v } : { ...settings, k: v });
  const capProps = hoursMode ? { min: 40, max: 4000, step: 40, unit: "hours" } : { unit: "trucks" };

  useEffect(() => {
    Promise.all([fetchRanking(10000), fetchSummary(), fetchHealth()])
      .then(([trucks, summary, health]) => setLoad({ state: "ready", trucks, summary, health }))
      .catch((e: Error) => setLoad({ state: "error", message: e.message }));
  }, []);

  const ready = load.state === "ready" ? load : null;
  const ranked = useMemo(
    () => (ready && plan ? rerank(ready.trucks, plan.matrix, plan.chosen.map((c) => c.vehicle_id)) : null),
    [ready, plan],
  );
  const hoursById = useMemo(() => new Map(plan?.chosen.map((c) => [c.vehicle_id, c.hours]) ?? []), [plan]);
  const chosenCount = plan?.totals.trucks ?? 0;
  const o = plan?.outcome;
  const capacityLabel = hoursMode
    ? `Capacity · ${fmtInt(settings.hours)} h · ${fmtInt(chosenCount)} trucks`
    : chosenCount < settings.k ? `Worth it · ${fmtInt(chosenCount)} of ${fmtInt(settings.k)} slots` : `Capacity · ${fmtInt(chosenCount)} trucks`;

  return (
    <>
      <a className="skip" href="#board">Skip to the board</a>
      <header className="band">
        <div className="band-inner">
          <nav className="topnav" aria-label="Sections">
            <span className="wordmark">
              <svg viewBox="0 0 32 32" aria-hidden="true"><rect x="5" y="20" width="22" height="3" /><rect className="hot" x="5" y="8" width="5" height="9" /><rect x="12" y="11" width="5" height="6" /><rect x="19" y="14" width="5" height="3" /></svg>
              Fleet Health
            </span>
            <a href="#board">Board</a>
            <a href="#evidence">Evidence</a>
            <a href="#method">Method</a>
          </nav>

          <div className="question">
            <h1>
              {hoursMode ? <>The workshop has <span className="k-num num">{fmtInt(settings.hours)}</span> hours.</>
                : <>The workshop can take <span className="k-num num">{settings.k}</span> trucks.</>}
              <span className="answer"> Which ones, and why?</span>
            </h1>
            <CapacityControl k={capValue} onChange={setCap} {...capProps} />
            <p className="outcome" aria-live="polite">
              {ready && plan && o ? (
                <>
                  Bring in the <strong className="num">{fmtInt(chosenCount)}</strong> trucks above the line. On this fleet
                  they include <strong className="num">{o.caught}</strong> of the {o.failing} trucks that really failed
                  within 48 steps (a random pick: about <strong className="num">{fmt1(o.random_expected)}</strong>) and{" "}
                  {o.saving_pct >= 0 ? "cut" : "raise"} total cost by{" "}
                  <strong className="num">{fmt1(Math.abs(o.saving_pct))}%</strong> at your prices.
                </>
              ) : planError ? (
                <span>The plan could not be computed: {planError}</span>
              ) : load.state === "error" ? null : (
                <span className="loading-line">Ranking {fmtInt(5046)} trucks…</span>
              )}
            </p>
          </div>
        </div>
      </header>

      <main>
        {load.state === "error" && (
          <div className="error" role="alert">
            <h2>The board could not load</h2>
            <p>{load.message}</p>
            <p>Start the API (<code>uvicorn src.api:app</code>) after running <code>python -m src.predict</code> and <code>python -m src.summary</code>, then reload.</p>
          </div>
        )}
        {load.state === "loading" && (
          <div className="skeleton" aria-hidden="true">
            {Array.from({ length: 8 }, (_, i) => <div key={i} className="skeleton-row" style={{ animationDelay: `${i * 60}ms` }} />)}
          </div>
        )}
        {ready && (
          <>
            <WorkshopSettings settings={settings} plan={plan} onChange={setSettings} />
            {ranked && plan && (
              <Board
                trucks={ranked}
                k={chosenCount}
                matrix={plan.matrix}
                capacityLabel={capacityLabel}
                hoursById={hoursMode ? hoursById : null}
                capacity={<CapacityControl k={capValue} onChange={setCap} compact {...capProps} />}
                capacityName={hoursMode ? "Hours" : "Capacity"}
              />
            )}
            <Evidence summary={ready.summary} k={Math.max(1, chosenCount)} />
            <Method matrix={plan?.matrix} custom={settings.visitCost !== DEFAULT_SETTINGS.visitCost || settings.breakdownCost !== DEFAULT_SETTINGS.breakdownCost} />
          </>
        )}
      </main>

      <footer className="foot">
        <p>
          Data: SCANIA Component X, version 3, CC BY 4.0 (<a href="https://doi.org/10.5878/bnh5-ka77">doi.org/10.5878/bnh5-ka77</a>).
          Not affiliated with Scania. {ready && <>Model serving: <code>{ready.health.model}</code>.</>}
        </p>
        <p className="fine">Simulated fleet; costs, capacity and time unit are assumptions. Built as a student project.</p>
      </footer>
    </>
  );
}
