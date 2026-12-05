import type { Summary } from "../api";
import { fmt1, fmtInt } from "../model";

const W = 720;
const H = 300;
const PAD = { l: 44, r: 24, t: 20, b: 40 };

/** Failures caught in the top K on the simulated fleet: the model against random choice. */
function CatchCurve({ v, k }: { v: Summary["validation"]; k: number }) {
  const n = v.caught_by_k.length;
  const yMax = Math.ceil(Math.max(v.caught_by_k[n - 1], v.random_by_k[n - 1]) / 10) * 10;
  const x = (kk: number) => PAD.l + ((kk - 1) / (n - 1)) * (W - PAD.l - PAD.r);
  const y = (c: number) => H - PAD.b - (c / yMax) * (H - PAD.t - PAD.b);
  const path = (arr: number[]) => arr.map((c, i) => `${i ? "L" : "M"}${x(i + 1).toFixed(1)},${y(c).toFixed(1)}`).join("");
  const kk = Math.min(k, n);
  const caught = v.caught_by_k[kk - 1];
  const rand = v.random_by_k[kk - 1];
  const yTicks = Array.from({ length: yMax / 10 + 1 }, (_, i) => i * 10).filter((t) => t % (yMax > 40 ? 20 : 10) === 0);
  const labelRight = x(kk) > W - 200;

  return (
    <figure className="curve">
      <svg viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label={`At ${kk} trucks the model's list holds ${caught} of the ${v.failing} trucks that failed; random choice holds about ${fmt1(rand)}.`}>
        {yTicks.map((t) => (
          <g key={t}>
            <line className="grid" x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} />
            <text className="tick" x={PAD.l - 10} y={y(t) + 4} textAnchor="end">{t}</text>
          </g>
        ))}
        {[1, 100, 200, 300, 400, 500].filter((t) => t <= n).map((t) => (
          <text key={t} className="tick" x={x(t)} y={H - PAD.b + 22} textAnchor="middle">{t}</text>
        ))}
        <text className="axis" x={W - PAD.r} y={H - 6} textAnchor="end">trucks serviced (K)</text>
        <path className="line random" d={path(v.random_by_k)} />
        <path className="line model" d={path(v.caught_by_k)} />
        <line className="k-marker" x1={x(kk)} x2={x(kk)} y1={PAD.t - 6} y2={H - PAD.b} />
        <circle className="dot model" cx={x(kk)} cy={y(caught)} r={5} />
        <circle className="dot random" cx={x(kk)} cy={y(rand)} r={4} />
        <g transform={`translate(${x(kk) + (labelRight ? -12 : 12)}, ${PAD.t + 10})`}>
          <text className="callout" textAnchor={labelRight ? "end" : "start"}>{caught} caught by the model</text>
          <text className="callout dim" y={18} textAnchor={labelRight ? "end" : "start"}>{fmt1(rand)} by random choice</text>
        </g>
      </svg>
      <figcaption>
        Known outcome on the simulated fleet ({fmtInt(v.vehicles)} validation trucks, {v.failing} failed within 48 steps).
        The marker follows your capacity.
      </figcaption>
    </figure>
  );
}

const MODEL_NAMES: Record<string, string> = {
  floor: "Do nothing (always class 0)",
  lightgbm_no_age: "Champion: LightGBM without age features",
  rsf_survival: "Challenger: random survival forest",
};
const nameOf = (raw: string) => MODEL_NAMES[Object.keys(MODEL_NAMES).find((k) => raw.startsWith(k)) ?? ""] ?? raw;

export function Evidence({ summary, k }: { summary: Summary; k: number }) {
  const t = summary.test;
  const floor = t.models.find((m) => m.model.startsWith("floor"));
  const champ = t.models.find((m) => m.model.includes("champion"));
  const saving = floor && champ ? 1 - champ.total_cost / floor.total_cost : null;
  const testK = (method: string) => t.by_k.filter((r) => r.method.includes(method));
  const flagged = champ ? champ.caught_1to4 + champ.false_alarms : null;
  const atK100 = testK("champion").find((r) => r.k === 100);

  return (
    <section className="evidence" id="evidence" aria-labelledby="evidence-title">
      <h2 id="evidence-title">Does the list work?</h2>
      <div className="evidence-grid">
        <CatchCurve v={summary.validation} k={k} />
        <div className="test-panel">
          <p className="test-claim">
            On {fmtInt(t.vehicles)} held-out trucks, scored once after every choice was frozen, servicing every truck the
            champion flags{flagged !== null && <> ({fmtInt(flagged)}, {Math.round((100 * flagged) / t.vehicles)}% of the fleet)</>} cut
            total cost{saving !== null && <> by <strong className="num">{Math.round(saving * 100)}%</strong></>} against doing nothing.
            {atK100 && floor && <> A workshop that takes only 100 cuts it by <strong className="num">{Math.round((1 - atK100.fleet_cost / floor.total_cost) * 100)}%</strong>.</>}
          </p>
          <table className="test-table">
            <thead>
              <tr><th scope="col">Test set</th><th scope="col" className="num">Total cost</th><th scope="col" className="num">Failing trucks flagged</th><th scope="col" className="num">False alarms</th></tr>
            </thead>
            <tbody>
              {t.models.map((m) => (
                <tr key={m.model} className={m.model.includes("champion") ? "champ" : ""}>
                  <th scope="row">{nameOf(m.model)}</th>
                  <td className="num">{fmtInt(m.total_cost)}</td>
                  <td className="num">{fmtInt(m.caught_1to4)} <span className="dim">of {t.failing}</span></td>
                  <td className="num">{fmtInt(m.false_alarms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <table className="test-table k-table">
            <thead>
              <tr><th scope="col">Failing trucks in the top K (test)</th>{testK("champion").map((r) => <th key={r.k} scope="col" className="num">K = {r.k}</th>)}</tr>
            </thead>
            <tbody>
              {(["champion", "challenger", "random"] as const).map((m) => (
                <tr key={m} className={m === "champion" ? "champ" : ""}>
                  <th scope="row">{m === "random" ? "Random choice (mean of 200)" : nameOf(testK(m)[0]?.method ?? m)}</th>
                  {testK(m).map((r) => <td key={r.k} className="num">{Number.isInteger(r.caught_1to4) ? r.caught_1to4 : fmt1(r.caught_1to4)}</td>)}
                </tr>
              ))}
              {floor && (
                <tr className="cost-row">
                  <th scope="row">Champion: total fleet cost (doing nothing: {fmtInt(floor.total_cost)})</th>
                  {testK("champion").map((r) => (
                    <td key={r.k} className="num">{fmtInt(r.fleet_cost)} <span className="dim">−{Math.round((1 - r.fleet_cost / floor.total_cost) * 100)}%</span></td>
                  ))}
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div className="limits">
        <h3>What this does not show</h3>
        <ul>
          <li><strong>The fleet is simulated.</strong> Validation trucks at their last readout stand in for a live fleet.</li>
          <li><strong>Costs and capacity are assumptions,</strong> not Scania figures, and the time unit is not stated in the data. A false alarm is assumed to cost 7 to 10 against 200 to 500 for a miss; the 32% depends on that.</li>
          <li><strong>Most failing trucks are still missed</strong> at small K: the list holds 3.5 to 5 times more failing trucks than a random pick, not all of them.</li>
          <li><strong>Exact timing is weak.</strong> Trucks in the 12 to 48 step windows are rarely named exactly; most alarms say 0 to 6.</li>
          <li><strong>Age does not transfer.</strong> Risk rises with age in training but not in validation, so age features were removed.</li>
        </ul>
      </div>
    </section>
  );
}
