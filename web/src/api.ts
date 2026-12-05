/** Types and fetchers for the Fleet Health API (same origin in production, proxied in dev). */

export type ClassKey = "class_0" | "class_1" | "class_2" | "class_3" | "class_4";

export interface Truck {
  vehicle_id: number;
  time_step: number;
  probabilities: Record<ClassKey, number>;
  predicted_class: number;
  expected_cost_if_ignored: number;
  cost_avoided: number;
  service_class: number;
  top_reasons: string;
}

export interface Health {
  status: string;
  model: string;
  risk_factor: number;
  fleet_vehicles: number;
}

export interface Summary {
  test: {
    vehicles: number;
    failing: number;
    class4: number;
    models: { model: string; total_cost: number; recall_1to4: number; caught_1to4: number; false_alarms: number }[];
    by_k: { k: number; method: string; caught_1to4: number; fleet_cost: number }[];
  };
  validation: {
    vehicles: number;
    failing: number;
    model: string;
    caught_by_k: number[];
    random_by_k: number[];
  };
}

export interface PlanSettings {
  visitCost: number;
  breakdownCost: number;
  mode: "trucks" | "hours";
  k: number;
  hours: number;
  hoursEarly: number;
  hoursLate: number;
}

export interface Plan {
  matrix: number[][];
  break_even_risk: number;
  worth_servicing: number;
  chosen: { vehicle_id: number; act_class: number; cost_avoided: number; hours: number }[];
  totals: { trucks: number; hours: number; expected_cost_avoided: number };
  outcome: null | {
    fleet: string;
    failing: number;
    caught: number;
    random_expected: number;
    floor_cost: number;
    plan_cost: number;
    saving_pct: number;
  };
}

async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, { signal });
  if (!r.ok) throw new Error(`${path} answered ${r.status}: ${(await r.text()).slice(0, 160)}`);
  return r.json() as Promise<T>;
}

export const fetchHealth = () => get<Health>("/health");
/** The fleet ranked by expected cost avoided; we only ever show the top part. */
export const fetchRanking = (n: number) => get<Truck[]>(`/schedule?k=${n}`);
export const fetchSummary = () => get<Summary>("/summary");

/** A plan under the planner's own prices and capacity (trucks, or hours with a knapsack). */
export function fetchPlan(s: PlanSettings, signal?: AbortSignal) {
  const q = new URLSearchParams({
    visit_cost: String(s.visitCost),
    breakdown_cost: String(s.breakdownCost),
    hours_early: String(s.hoursEarly),
    hours_late: String(s.hoursLate),
  });
  if (s.mode === "hours") q.set("hours", String(s.hours));
  else q.set("k", String(s.k));
  return get<Plan>(`/plan?${q}`, signal);
}
