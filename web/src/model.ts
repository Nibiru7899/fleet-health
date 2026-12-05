/** Domain facts shared by the views: classes, the cost matrix, number formats, feature names. */
import type { ClassKey, Truck } from "./api";

export const CLASSES = [0, 1, 2, 3, 4] as const;
export const CLASS_KEYS: ClassKey[] = ["class_0", "class_1", "class_2", "class_3", "class_4"];

/** Time left before failure, in time steps (the dataset does not state the unit). */
export const CLASS_WINDOW: Record<number, string> = {
  0: "more than 48",
  1: "24 to 48",
  2: "12 to 24",
  3: "6 to 12",
  4: "0 to 6",
};

/** Rows = actual class, columns = predicted class. This project's assumption, not Scania figures. */
export const COST: number[][] = [
  [0, 7, 8, 9, 10],
  [200, 0, 7, 8, 9],
  [300, 200, 0, 7, 8],
  [400, 300, 200, 0, 7],
  [500, 400, 300, 200, 0],
];

/** Expected cost of each possible decision j: sum over actual k of P(k) * matrix[k][j]. */
export function expectedCosts(t: Truck, matrix: number[][] = COST): number[] {
  return CLASSES.map((j) => CLASSES.reduce<number>((s, k) => s + t.probabilities[CLASS_KEYS[k]] * matrix[k][j], 0));
}

/**
 * The fleet under a planner's cost matrix: every truck's cost avoided and action recomputed,
 * the trucks the plan chose first (in the plan's order), then the rest by cost avoided.
 */
export function rerank(trucks: Truck[], matrix: number[][], chosen: number[]): Truck[] {
  const scored = trucks.map((t) => {
    const ec = expectedCosts(t, matrix);
    let best = 1;
    for (let j = 2; j < ec.length; j++) if (ec[j] < ec[best]) best = j;
    const cheapest = ec.indexOf(Math.min(...ec));
    return { ...t, expected_cost_if_ignored: ec[0], cost_avoided: ec[0] - ec[best], service_class: best, predicted_class: cheapest };
  });
  const byId = new Map(scored.map((t) => [t.vehicle_id, t]));
  const picked = new Set(chosen);
  const head = chosen.map((id) => byId.get(id)).filter((t): t is Truck => t !== undefined);
  const rest = scored.filter((t) => !picked.has(t.vehicle_id)).sort((x, y) => y.cost_avoided - x.cost_avoided);
  return [...head, ...rest];
}

export const riskWithin48 = (t: Truck) => 1 - t.probabilities.class_0;

const int = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });
const one = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
export const fmtInt = (n: number) => int.format(n);
export const fmt1 = (n: number) => one.format(n);
export const fmtPct = (p: number) => `${Math.round(p * 100)}%`;

const COUNTERS = new Set(["171", "666", "427", "837", "309", "835", "370", "100"]);

/** Plain words for an anonymised feature code, e.g. 309_0_rate_all. */
export function describeFeature(code: string): string {
  if (code === "dt") return "time since the previous readout";
  const spec = code.match(/^Spec_(\d)$/);
  if (spec) return `vehicle specification ${spec[1]}`;
  const m = code.match(/^(\d+)_(\d+)(?:_(rate_all|rate_w|rate|share_w|share))?$/);
  if (!m) return code;
  const [, sensor, bin, kind] = m;
  const what = COUNTERS.has(sensor) ? `counter ${sensor}` : `bin ${bin} of histogram ${sensor}`;
  switch (kind) {
    case "rate": return `how fast ${what} grew since the previous readout`;
    case "rate_w": return `how fast ${what} grew over the last 5 readouts`;
    case "rate_all": return `average growth of ${what} over the truck's life`;
    case "share": return `share of histogram ${sensor} sitting in bin ${bin}`;
    case "share_w": return `share of recent use (last 5 readouts) in bin ${bin} of histogram ${sensor}`;
    default: return `raw value of ${what}`;
  }
}

/** The reasons string from the API, split into codes (LightGBM gives codes; the forest adds "high"/"low"). */
export const reasons = (t: Truck) => t.top_reasons.split(",").map((s) => s.trim()).filter(Boolean);
