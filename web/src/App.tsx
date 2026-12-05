import { useEffect, useState } from "react";
import { flushSync } from "react-dom";
import { fetchHealth, fetchRanking, fetchSummary, type Health, type Summary, type Truck } from "./api";
import { Board } from "./components/Board";
import { CapacityControl } from "./components/CapacityControl";
import { Evidence } from "./components/Evidence";
import { Method } from "./components/Method";
import { fmt1, fmtInt } from "./model";

type Load = { state: "loading" } | { state: "error"; message: string } | { state: "ready"; trucks: Truck[]; summary: Summary; health: Health };

/** Move the capacity line with a view transition where the browser supports it. */
function useCapacity(initial: number): [number, (k: number) => void] {
  const [k, setK] = useState(initial);
  const change = (next: number) => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!document.startViewTransition || reduce) return setK(next);
    document.startViewTransition(() => flushSync(() => setK(next)));
  };
  return [k, change];
}

export default function App() {
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const [k, setK] = useCapacity(100);

  useEffect(() => {
    Promise.all([fetchRanking(10000), fetchSummary(), fetchHealth()])
      .then(([trucks, summary, health]) => setLoad({ state: "ready", trucks, summary, health }))
      .catch((e: Error) => setLoad({ state: "error", message: e.message }));
  }, []);

  const ready = load.state === "ready" ? load : null;
  const v = ready?.summary.validation;
  const caught = v ? v.caught_by_k[Math.min(k, v.caught_by_k.length) - 1] : null;
  const random = v ? v.random_by_k[Math.min(k, v.random_by_k.length) - 1] : null;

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
              The workshop can take <span className="k-num num">{k}</span> trucks.
              <span className="answer"> Which ones, and why?</span>
            </h1>
            <CapacityControl k={k} onChange={setK} />
            <p className="outcome" aria-live="polite">
              {ready && caught !== null && random !== null ? (
                <>
                  Bring in the top <strong className="num">{fmtInt(k)}</strong> below. On this fleet they include{" "}
                  <strong className="num">{caught}</strong> of the {v!.failing} trucks that really failed within 48 steps;
                  a random pick of {fmtInt(k)} would include about <strong className="num">{fmt1(random)}</strong>.
                </>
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
            <Board trucks={ready.trucks} k={k} onK={setK} />
            <Evidence summary={ready.summary} k={k} />
            <Method />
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
