import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { Truck } from "../api";
import { CLASS_WINDOW, describeFeature, fmt1, fmtInt, fmtPct, reasons, riskWithin48 } from "../model";
import { TimeLeftStrip } from "./TimeLeftStrip";
import { TruckDetail } from "./TruckDetail";

const BELOW_LINE = 12; // near-misses shown under the capacity line
const MORE = 40;

interface Props {
  trucks: Truck[];
  /** Trucks above the capacity line (the plan's chosen set). */
  k: number;
  matrix: number[][];
  capacityLabel: string;
  capacity: ReactNode;
  capacityName: string;
  /** Job hours of chosen trucks, when planning by hours. */
  hoursById: Map<number, number> | null;
}

/** The ranked dispatch board, cut by the capacity line after row K. */
export function Board({ trucks, k, matrix, capacityLabel, capacity, capacityName, hoursById }: Props) {
  const [open, setOpen] = useState<number | null>(null);
  const [extra, setExtra] = useState(0);
  const [query, setQuery] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const rowRefs = useRef(new Map<number, HTMLTableRowElement>());

  const shown = Math.min(trucks.length, k + BELOW_LINE + extra);
  const rankOf = useMemo(() => new Map(trucks.map((t, i) => [t.vehicle_id, i])), [trucks]);
  const maxAvoided = Math.max(1e-9, ...trucks.slice(0, 50).map((t) => t.cost_avoided));

  useEffect(() => setExtra(0), [k]);

  function find(e: React.FormEvent) {
    e.preventDefault();
    const id = Number(query.trim());
    const rank = rankOf.get(id);
    if (!Number.isInteger(id) || rank === undefined) {
      setNotice(`No truck ${query.trim() || "?"} in this fleet.`);
      return;
    }
    if (rank >= shown) setExtra(rank - k - BELOW_LINE + 6);
    setOpen(id);
    setNotice(rank < k ? `Truck ${id} is on the list, rank ${rank + 1}.` : `Truck ${id} waits: rank ${rank + 1}, below the capacity line.`);
    requestAnimationFrame(() => rowRefs.current.get(id)?.scrollIntoView({ block: "center", behavior: "smooth" }));
  }

  const avoidedTotal = trucks.slice(0, k).reduce((s, t) => s + t.cost_avoided, 0);

  return (
    <section className="board" id="board" aria-labelledby="board-title">
      <div className="board-head">
        <h2 id="board-title">The board</h2>
        <p className="lede">
          Every truck ranked by the cost its service is expected to avoid. The top {fmtInt(k)} together avoid an
          expected <strong className="num">{fmtInt(avoidedTotal)}</strong> in cost units.
        </p>
      </div>

      <div className="board-tools">
        <div className="tool">
          <span className="tool-label" id="cap-label">{capacityName}</span>
          {capacity}
        </div>
        <form className="find" onSubmit={find} role="search">
          <label className="tool-label" htmlFor="find-truck">Find a truck</label>
          <input id="find-truck" inputMode="numeric" placeholder="vehicle id, e.g. 12314" value={query}
            onChange={(e) => { setQuery(e.target.value); setNotice(null); }} />
          <button type="submit">Find</button>
        </form>
        <p className="find-notice" aria-live="polite">{notice}</p>
      </div>

      <div className="table-wrap">
        <table className="ranking">
          <thead>
            <tr>
              <th scope="col" className="num col-rank">Rank</th>
              <th scope="col" className="col-id">Truck</th>
              <th scope="col" className="col-strip">Failure risk by time left</th>
              <th scope="col" className="num col-risk">Fails ≤ 48</th>
              <th scope="col" className="col-act">Act as</th>
              <th scope="col" className="num col-avoid">Cost avoided</th>
              <th scope="col" className="col-why">Why</th>
            </tr>
          </thead>
          <tbody>
            {trucks.slice(0, shown).map((t, i) => {
              const isOpen = open === t.vehicle_id;
              const below = i >= k;
              return (
                <Fragment key={t.vehicle_id}>
                  {i === k && (
                    <tr className="capacity-row" aria-label={`Capacity line: the plan takes ${k} trucks`}>
                      <td colSpan={7}>
                        <div className="capacity-line">
                          <span className="capacity-tag">{capacityLabel}</span>
                          <span className="capacity-note">below this line the trucks wait</span>
                        </div>
                      </td>
                    </tr>
                  )}
                  <tr
                    ref={(el) => { if (el) rowRefs.current.set(t.vehicle_id, el); else rowRefs.current.delete(t.vehicle_id); }}
                    className={`truck${below ? " below" : ""}${isOpen ? " open" : ""}`}
                    onClick={() => setOpen(isOpen ? null : t.vehicle_id)}
                  >
                    <td className="num rank">{i + 1}</td>
                    <th scope="row" className="id">
                      <button type="button" aria-expanded={isOpen} aria-controls={`detail-${t.vehicle_id}`}
                        onClick={(e) => { e.stopPropagation(); setOpen(isOpen ? null : t.vehicle_id); }}>
                        <span className="num">{t.vehicle_id}</span>
                        <svg className="chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M5 6l3 3 3-3" /></svg>
                      </button>
                    </th>
                    <td><TimeLeftStrip truck={t} /></td>
                    <td className="num risk">{fmtPct(riskWithin48(t))}</td>
                    <td className="act"><span className={`act-dot c${t.service_class}`} aria-hidden="true" />{CLASS_WINDOW[t.service_class]} steps{hoursById?.has(t.vehicle_id) && <span className="act-hours num"> · {hoursById.get(t.vehicle_id)} h</span>}</td>
                    <td className="num avoid">
                      <span className="avoid-bar" style={{ width: `${Math.max(0, t.cost_avoided / maxAvoided) * 100}%` }} aria-hidden="true" />
                      <span className="avoid-val">{fmt1(t.cost_avoided)}</span>
                    </td>
                    <td className="why">
                      {reasons(t).slice(0, 2).map((r) => <code key={r} title={describeFeature(r.split(" ")[0])}>{r.split(" ")[0]}</code>)}
                    </td>
                  </tr>
                  {isOpen && (
                    <tr className="detail-row" id={`detail-${t.vehicle_id}`}>
                      <td colSpan={7}><TruckDetail truck={t} matrix={matrix} /></td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>

      {shown < trucks.length && (
        <div className="more">
          <button type="button" onClick={() => setExtra((x) => x + MORE)}>Show {MORE} more waiting trucks</button>
          <span className="fine">{fmtInt(trucks.length - shown)} more below</span>
        </div>
      )}
    </section>
  );
}
