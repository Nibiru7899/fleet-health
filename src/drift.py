"""Drift monitoring with Evidently: compare incoming vehicles with the training reference.

Monitored: the champion's top features. Three comparisons are run:
1. train (one random readout per vehicle) vs the validation fleet: a real comparison.
2. validation half A (reference) vs half B (SIMULATED new arrivals): no drift expected.
3. half A vs half B with INJECTED drift (simulated): drift expected.

Run from the project root:  python -m src.drift
"""
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import PROCESSED_DIR, ROOT
from src.features import build_features, last_readout
from src.predict import load_model

SEED: int = 42
N_DRIFT_FEATURES: int = 20
SAMPLE: int = 2000            # rows per side; K-S tests flag tiny differences on huge samples
DRIFT_SHARE_ALERT: float = 0.3  # alert when more than 30% of monitored features drift
REFERENCE_PATH = PROCESSED_DIR / "drift_reference.parquet"
REPORTS_DIR = ROOT / "reports"
P = PROCESSED_DIR.as_posix()


def monitored_features(saved: dict, n: int = N_DRIFT_FEATURES) -> list[str]:
    """The champion's n most important features (LightGBM gain), else its first n columns."""
    try:
        booster = saved["model"].estimator.estimator.booster_
        gain = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
        return gain.sort_values(ascending=False).head(n).index.tolist()
    except AttributeError:
        return list(saved["columns"])[:n]


def build_reference(columns: list[str]) -> pd.DataFrame:
    """One random readout per train vehicle, sampled, saved for later runs."""
    if REFERENCE_PATH.exists():
        ref = pd.read_parquet(REFERENCE_PATH)
        if set(columns) <= set(ref.columns):
            return ref[columns]
    readouts = duckdb.sql(f"SELECT * FROM '{P}/train_operational_readouts.parquet'").df()
    specs = duckdb.sql(f"SELECT * FROM '{P}/train_specifications.parquet'").df()
    feats = build_features(readouts, specs)
    ref = feats.groupby("vehicle_id", group_keys=False).sample(n=1, random_state=SEED)
    ref = ref.sample(n=min(SAMPLE, len(ref)), random_state=SEED)[columns].reset_index(drop=True)
    ref.to_parquet(REFERENCE_PATH, index=False)
    return ref


def inject_drift(batch: pd.DataFrame, columns: list[str], factor: float = 1.5, seed: int = SEED) -> pd.DataFrame:
    """SIMULATED drift: scale half of the monitored features by `factor` (e.g. a sensor recalibration)."""
    out = batch.copy()
    rng = np.random.default_rng(seed)
    for c in rng.choice(columns, size=len(columns) // 2, replace=False):
        out[c] = out[c] * factor
    return out


def drift_check(reference: pd.DataFrame, current: pd.DataFrame, html: Path | None = None) -> dict:
    """Run Evidently's data drift preset. Returns share of drifted features and which ones."""
    cur = current[reference.columns].sample(n=min(SAMPLE, len(current)), random_state=SEED)
    snap = Report([DataDriftPreset()]).run(current_data=cur, reference_data=reference)
    if html is not None:
        html.parent.mkdir(parents=True, exist_ok=True)
        snap.save_html(str(html))
    metrics = snap.dict()["metrics"]
    summary = next(m for m in metrics if m["metric_name"].startswith("DriftedColumnsCount"))
    drifted = []
    for m in metrics:
        if not m["metric_name"].startswith("ValueDrift"):
            continue
        value, thr = float(m["value"]), m["config"]["threshold"]
        # p-value tests drift when small; distance measures (Wasserstein, Jensen-Shannon...) when large
        is_drift = value < thr if "p_value" in m["config"]["method"] else value >= thr
        if is_drift:
            drifted.append(m["config"]["column"])
    share = float(summary["value"]["share"])
    return {"drift_share": share, "drifted": drifted, "alert": share > DRIFT_SHARE_ALERT}


def validation_fleet() -> pd.DataFrame:
    """Features of every validation vehicle at its latest readout (the fleet the model was chosen on)."""
    readouts = duckdb.sql(f"SELECT * FROM '{P}/validation_operational_readouts.parquet'").df()
    specs = duckdb.sql(f"SELECT * FROM '{P}/validation_specifications.parquet'").df()
    return last_readout(build_features(readouts, specs))


def split_halves(fleet: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random split by vehicle: half A is the reference, half B plays new arrivals (simulated)."""
    in_a = np.random.default_rng(seed).random(len(fleet)) < 0.5
    return fleet.loc[in_a].reset_index(drop=True), fleet.loc[~in_a].reset_index(drop=True)


def run_all() -> pd.DataFrame:
    """The three comparisons; writes one HTML report each to reports/."""
    saved = load_model()
    cols = monitored_features(saved)
    fleet = validation_fleet()
    a, b = split_halves(fleet)
    rows = []
    for label, ref, cur, html in [
        ("train vs validation fleet (real)", build_reference(cols), fleet, "drift_train_vs_validation.html"),
        ("validation A vs B (simulated arrivals)", a[cols], b, "drift_simulated_no_drift.html"),
        ("validation A vs B + injected x1.5 on half the features (simulated)", a[cols], inject_drift(b, cols),
         "drift_simulated_injected.html"),
    ]:
        res = drift_check(ref, cur, REPORTS_DIR / html)
        rows.append({"comparison": label, "drift_share": res["drift_share"], "n_drifted": len(res["drifted"]),
                     "alert": res["alert"], "drifted": ", ".join(res["drifted"][:6])})
    return pd.DataFrame(rows)


def main() -> None:
    out = run_all()
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
