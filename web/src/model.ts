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

/** Expected cost of each possible decision j: sum over actual k of P(k) * COST[k][j]. */
export function expectedCosts(t: Truck): number[] {
  return CLASSES.map((j) => CLASSES.reduce<number>((s, k) => s + t.probabilities[CLASS_KEYS[k]] * COST[k][j], 0));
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
