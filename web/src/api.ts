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

async function get<T>(path: string): Promise<T> {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path} answered ${r.status}: ${(await r.text()).slice(0, 160)}`);
  return r.json() as Promise<T>;
}

export const fetchHealth = () => get<Health>("/health");
/** The fleet ranked by expected cost avoided; we only ever show the top part. */
export const fetchRanking = (n: number) => get<Truck[]>(`/schedule?k=${n}`);
export const fetchSummary = () => get<Summary>("/summary");
