import { CLASS_WINDOW, COST } from "../model";

const STEPS = [
  { title: "Readouts", text: "8 counters and 6 histograms per readout, read with DuckDB and checked with Pandera." },
  { title: "Features", text: "Rates and histogram shares from the current and earlier readouts only. Age features removed." },
  { title: "Probabilities", text: "LightGBM gives each truck a probability for each time-left window, calibrated on held-out trucks." },
  { title: "Expected cost", text: "Probabilities times the cost matrix give the cost of every decision. The cheapest one is the prediction." },
  { title: "Ranking", text: "Cost of leaving a truck minus cost of servicing it. The workshop takes the K largest." },
];

export function Method({ matrix = COST, custom = false }: { matrix?: number[][]; custom?: boolean }) {
  return (
    <section className="method" id="method" aria-labelledby="method-title">
      <h2 id="method-title">How a truck gets its place</h2>
      <ol className="flow">
        {STEPS.map((s) => (
          <li key={s.title}>
            <h3>{s.title}</h3>
            <p>{s.text}</p>
          </li>
        ))}
      </ol>
      <div className="matrix-wrap">
        <table className="matrix">
          <caption>
            {custom ? (
              <>The cost matrix at your prices. Rows are what really happens, columns what the workshop acts on.</>
            ) : (
              <>The cost matrix (assumed). Missing a failure costs 200 to 500; a false alarm costs 7 to 10, so a few percent
              of risk is already worth acting on. Change the prices above to see yours.</>
            )}
          </caption>
          <thead>
            <tr>
              <th scope="col">Actual time left (rows) / treated as (columns)</th>
              {matrix.map((_, j) => <th key={j} scope="col" className="num">{j === 0 ? "leave" : CLASS_WINDOW[j]}</th>)}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                <th scope="row">{CLASS_WINDOW[i]} steps</th>
                {row.map((c, j) => (
                  <td key={j} className={`num${c === 0 ? " zero" : j < i ? " miss" : ""}`}>{Number.isInteger(c) ? c : c.toFixed(1)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
