import type { Truck } from "../api";
import { CLASSES, CLASS_KEYS, CLASS_WINDOW, describeFeature, expectedCosts, fmt1, fmtPct, reasons } from "../model";

/** The arithmetic behind one truck's place on the board, opened in place under its row. */
export function TruckDetail({ truck, matrix }: { truck: Truck; matrix: number[][] }) {
  const costs = expectedCosts(truck, matrix);
  const best = truck.service_class;
  const maxP = Math.max(...CLASS_KEYS.map((k) => truck.probabilities[k]));
  return (
    <div className="detail">
      <section className="detail-block">
        <h4>Time left before failure</h4>
        <ul className="prob-bars">
          {[...CLASSES].reverse().map((c) => {
            const v = truck.probabilities[CLASS_KEYS[c]];
            return (
              <li key={c}>
                <span className="prob-label">{CLASS_WINDOW[c]} steps</span>
                <span className="prob-track"><span className={`prob-fill c${c}`} style={{ width: `${(v / maxP) * 100}%` }} /></span>
                <span className="num">{fmtPct(v)}</span>
              </li>
            );
          })}
        </ul>
      </section>

      <section className="detail-block">
        <h4>Expected cost of each decision, at your prices</h4>
        <table className="cost-table">
          <thead>
            <tr><th scope="col">Treat as</th>{CLASSES.map((j) => <th key={j} scope="col" className="num">{j === 0 ? "leave" : `class ${j}`}</th>)}</tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Expected cost</th>
              {costs.map((c, j) => (
                <td key={j} className={`num${j === 0 ? " ignore" : ""}${j === best ? " best" : ""}`}>{fmt1(c)}</td>
              ))}
            </tr>
          </tbody>
        </table>
        <p className="arith">
          Leaving it costs <strong className="num">{fmt1(costs[0])}</strong> on average; servicing it as class {best}
          {" "}costs <strong className="num">{fmt1(costs[best])}</strong>. Bringing it in avoids{" "}
          <strong className="num avoided">{fmt1(truck.cost_avoided)}</strong>.
        </p>
      </section>

      <section className="detail-block">
        <h4>What stands out</h4>
        <ul className="reason-list">
          {reasons(truck).map((r) => {
            const [code, dir] = r.split(" ");
            return (
              <li key={r}>
                <code>{code}</code>
                <span>{describeFeature(code)}{dir ? ` (${dir})` : ""}</span>
              </li>
            );
          })}
        </ul>
        <p className="fine">Sensor names are anonymised in the dataset, so reasons name codes, not parts.</p>
      </section>
    </div>
  );
}
