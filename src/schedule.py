"""Part 3: choose which K trucks the workshop should service.

Expected cost avoided by servicing truck i:
    not serviced -> we effectively predict class 0:   E[cost | 0] = sum_k p_k * COST[k, 0]
    serviced     -> we act on the best urgent class:  E[cost | j] minimised over j = 1..4
    avoided_i    = E[cost | 0] - min_j E[cost | j]
With equal job lengths the best plan is the K trucks with the largest avoided cost.
If job hours differ, a 0/1 knapsack (OR-Tools CP-SAT) picks the set with the most avoided
cost that fits the workshop hours. K, costs and hours are assumptions, not Scania figures.

Run from the project root:  python -m src.schedule
"""
import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

from src.config import PROCESSED_DIR
from src.evaluate import COST, expected_cost

K_VALUES: tuple[int, ...] = (50, 100, 250)
SEED: int = 42


def cost_avoided(proba: np.ndarray) -> np.ndarray:
    """Expected cost avoided by servicing each truck (can be negative for healthy trucks)."""
    ec = expected_cost(proba)
    return ec[:, 0] - ec[:, 1:].min(axis=1)


def service_class(proba: np.ndarray) -> np.ndarray:
    """The urgent class (1-4) with the lowest expected cost: what we act on if we service."""
    return expected_cost(proba)[:, 1:].argmin(axis=1) + 1


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores (ties broken by position, so results are repeatable)."""
    order = np.lexsort((np.arange(len(scores)), -np.asarray(scores, float)))
    return order[:k]


def knapsack(value: np.ndarray, hours: np.ndarray, capacity_hours: float, scale: int = 100) -> np.ndarray:
    """Pick trucks with the most total value whose job hours fit in capacity_hours (CP-SAT).

    Values and hours are scaled to integers. Trucks with value <= 0 are never worth picking.
    Returns the chosen indices, sorted by value (largest first).
    """
    value = np.asarray(value, float)
    hours = np.asarray(hours, float)
    candidates = np.flatnonzero(value > 0)
    model = cp_model.CpModel()
    pick = {i: model.NewBoolVar(f"x{i}") for i in candidates}
    model.Add(sum(int(round(hours[i] * scale)) * pick[i] for i in candidates) <= int(round(capacity_hours * scale)))
    model.Maximize(sum(int(round(value[i] * scale)) * pick[i] for i in candidates))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 30.0
    solver.parameters.random_seed = SEED
    solver.parameters.num_workers = 8
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("knapsack found no feasible plan")
    chosen = np.array([i for i in candidates if solver.Value(pick[i])], dtype=int)
    return chosen[np.argsort(-value[chosen], kind="stable")]


def job_hours(act_class: np.ndarray, early: float, late: float) -> np.ndarray:
    """Assumed job length: an early-warning check (act as class 1-2) or a near-failure repair (class 3-4)."""
    return np.where(np.asarray(act_class) >= 3, late, early).astype(float)


def plan_fleet(proba: np.ndarray, matrix: np.ndarray, k: int | None = None, capacity_hours: float | None = None,
               hours_early: float = 4.0, hours_late: float = 8.0) -> dict[str, np.ndarray]:
    """Choose trucks under a workshop's own cost matrix and capacity (trucks or hours).

    Trucks whose expected cost avoided is not positive are never chosen: servicing them is expected
    to cost more than it saves. With a truck limit: the k largest. With an hours limit: a 0/1 knapsack.
    Returns chosen indices (largest value first), and for every truck its cost avoided, action and hours.
    """
    ec = np.asarray(proba, float) @ matrix
    avoided = ec[:, 0] - ec[:, 1:].min(axis=1)
    act = ec[:, 1:].argmin(axis=1) + 1
    hours = job_hours(act, hours_early, hours_late)
    if capacity_hours is not None:
        chosen = knapsack(avoided, hours, capacity_hours)
    else:
        chosen = top_k(avoided, k if k is not None else len(avoided))
        chosen = chosen[avoided[chosen] > 0]
    return {"chosen": chosen, "cost_avoided": avoided, "act_class": act, "hours": hours}


def plan_outcome(y_true: np.ndarray, chosen: np.ndarray, act_class: np.ndarray | None = None) -> dict[str, float]:
    """What a plan achieves: failures caught and the fleet's total cost.

    Serviced trucks are treated as predicted act_class (default 4), the rest as class 0.
    """
    y_true = np.asarray(y_true, int)
    pred = np.zeros_like(y_true)
    pred[chosen] = 4 if act_class is None else act_class[chosen]
    return {
        "caught_1to4": int((y_true[chosen] > 0).sum()),
        "caught_c4": int((y_true[chosen] == 4).sum()),
        "fleet_cost": float(COST[y_true, pred].sum()),
    }


def compare_methods(val: pd.DataFrame, probas: dict[str, np.ndarray], n_random: int = 200) -> pd.DataFrame:
    """Failures caught at each K for random choice, highest time step, each model and a perfect oracle."""
    y = val["class_label"].to_numpy()
    rng = np.random.default_rng(SEED)
    rows = []
    for k in K_VALUES:
        rand = [plan_outcome(y, rng.choice(len(y), size=k, replace=False)) for _ in range(n_random)]
        rows.append({"K": k, "method": f"random (mean of {n_random})",
                     **{m: float(np.mean([r[m] for r in rand])) for m in rand[0]}})
        rows.append({"K": k, "method": "highest time_step", **plan_outcome(y, top_k(val["time_step"].to_numpy(), k))})
        for name, proba in probas.items():
            chosen = top_k(cost_avoided(proba), k)
            rows.append({"K": k, "method": name, **plan_outcome(y, chosen, service_class(proba))})
        rows.append({"K": k, "method": "perfect knowledge (upper bound)",
                     **plan_outcome(y, top_k(y + 1e-9 * np.arange(len(y))[::-1], k), np.maximum(y, 1))})
    out = pd.DataFrame(rows)
    out["share_of_1to4_caught_%"] = (100 * out["caught_1to4"] / int((y > 0).sum())).round(1)
    return out


def main() -> None:
    """Build the validation table of failures caught at each K and write reports/part3_schedule.md."""
    from src.train import REPORTS_DIR, load_eval, markdown_table

    val = load_eval("validation")
    names = {"logistic regression": "logreg_latest", "LightGBM (with age)": "lightgbm_history",
             "LightGBM (no age)": "lightgbm_no_age", "random survival forest (no age)": "rsf_survival"}
    probas = {}
    for label, file in names.items():
        d = pd.read_parquet(PROCESSED_DIR / f"validation_proba_{file}.parquet")
        assert (d["vehicle_id"].to_numpy() == val["vehicle_id"].to_numpy()).all()
        probas[label] = d[[f"p{k}" for k in range(5)]].to_numpy()
    table = compare_methods(val, probas)

    # Knapsack demo with unequal (simulated) job hours: same budget as K=100 jobs of 8 hours.
    rng = np.random.default_rng(SEED)
    hours = rng.choice([4.0, 8.0, 12.0], size=len(val))
    best = probas["random survival forest (no age)"]
    chosen = knapsack(cost_avoided(best), hours, capacity_hours=800)
    ranked = top_k(cost_avoided(best), len(val))
    greedy = ranked[np.cumsum(hours[ranked]) <= 800]
    y = val["class_label"].to_numpy()
    ks = pd.DataFrame([
        {"plan": "knapsack (CP-SAT)", "trucks": len(chosen), "hours": hours[chosen].sum(),
         "expected_cost_avoided": cost_avoided(best)[chosen].sum(), **plan_outcome(y, chosen, service_class(best))},
        {"plan": "rank by cost avoided until hours run out", "trucks": len(greedy), "hours": hours[greedy].sum(),
         "expected_cost_avoided": cost_avoided(best)[greedy].sum(), **plan_outcome(y, greedy, service_class(best))},
    ]).round(1)

    REPORTS_DIR.mkdir(exist_ok=True)
    show = table.copy()
    show[["caught_1to4", "caught_c4"]] = show[["caught_1to4", "caught_c4"]].round(1)
    show["fleet_cost"] = show["fleet_cost"].round(0).astype(int)
    text = "\n".join([
        "# Part 3: which K trucks to service (validation)",
        "",
        f"Validation: {len(val):,} vehicles, {int((y > 0).sum())} in classes 1-4 ({int((y == 4).sum())} in class 4). "
        "Models rank trucks by expected cost avoided. fleet_cost = total cost if the chosen trucks are serviced "
        "and the rest are left alone (floor with no service: 57,400). Costs and K are assumptions.",
        "",
        markdown_table(show[["K", "method", "caught_1to4", "share_of_1to4_caught_%", "caught_c4", "fleet_cost"]]),
        "",
        "## Unequal job hours (simulated: 4, 8 or 12 hours at random), 800 workshop hours, random survival forest",
        "",
        markdown_table(ks),
        "",
    ])
    (REPORTS_DIR / "part3_schedule.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
