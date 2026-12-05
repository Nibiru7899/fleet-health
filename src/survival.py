"""Part 3: random survival forest on one readout per vehicle.

Unlike the classifiers, this model keeps the censored trucks: a truck that was not repaired
tells us "it survived at least this long", which is exactly what survival models use.

Run from the project root:  python -m src.survival
"""
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import duckdb
import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

from src.config import PROCESSED_DIR, ROOT
from src.evaluate import N_CLASSES, confusion, cost_report, predict_min_cost, scale_risk, total_cost
from src.features import SPEC_COLS, build_features
from src.labels import EDGES
from src.train import MODELS_DIR, REPORTS_DIR, RISK_FACTORS, SEED, load_eval, markdown_table

P = PROCESSED_DIR.as_posix()
N_FEATURES: int = 40  # top no-age LightGBM features (by gain) used by the forest, to keep it fast
RSF_PARAMS: dict = {"n_estimators": 300, "min_samples_leaf": 30, "max_features": "sqrt"}
HORIZON: float = 49.0  # times beyond the last class edge (48) are censored here (administrative censoring)


def proba_from_survival(surv: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Turn survival curves into class probabilities.

    surv: (n, len(times)) values of S(t) = P(time left > t) at the given event times.
    p0 = S(48), p1 = S(24) - S(48), p2 = S(12) - S(24), p3 = S(6) - S(12), p4 = 1 - S(6).
    """
    def s_at(t: float) -> np.ndarray:
        # S is a step function: its value at t is the value at the last event time <= t.
        idx = np.searchsorted(times, t, side="right") - 1
        return np.ones(len(surv)) if idx < 0 else surv[:, idx]

    s6, s12, s24, s48 = (s_at(t) for t in EDGES)
    proba = np.column_stack([s48, s24 - s48, s12 - s24, s6 - s12, 1 - s6])
    return np.clip(proba, 0, 1)


def one_readout_per_vehicle(feats: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Pick one random readout of each vehicle (validation also sees vehicles at a random point)."""
    return feats.groupby("vehicle_id", group_keys=False).sample(n=1, random_state=seed).reset_index(drop=True)


def load_survival_train() -> pd.DataFrame:
    """Features of one random readout per train vehicle, with time left and repaired flag.

    Time left is rounded up to whole steps: this keeps 'time left <= 6' etc. unchanged
    (the class edges are whole numbers) and keeps the forest's memory small.
    """
    readouts = duckdb.sql(f"SELECT * FROM '{P}/train_operational_readouts.parquet'").df()
    specs = duckdb.sql(f"SELECT * FROM '{P}/train_specifications.parquet'").df()
    tte = duckdb.sql(f"SELECT * FROM '{P}/train_tte.parquet'").df()
    df = one_readout_per_vehicle(build_features(readouts, specs)).merge(tte, on="vehicle_id", validate="one_to_one")
    df["time_left"] = np.ceil(df["length_of_study_time_step"] - df["time_step"].astype(float))
    # We only need S(t) up to 48. Anything known to last longer is censored at HORIZON: no class
    # information is lost, and the forest stores ~49 time points per leaf instead of ~480.
    beyond = df["time_left"] > HORIZON
    df.loc[beyond, "time_left"] = HORIZON
    df.loc[beyond, "in_study_repair"] = 0
    return df


def top_lgbm_features(n: int) -> list[str]:
    """The n most useful features (total gain) of the Part 2 LightGBM without age features."""
    saved = joblib.load(MODELS_DIR / "lightgbm_no_age.joblib")
    booster = saved["model"].estimator.estimator.booster_  # Calibrated -> Frozen -> LGBMClassifier
    gain = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
    return gain.sort_values(ascending=False).head(n).index.tolist()


def prepare_x(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Numeric matrix for the forest: specs become integer codes (Cat3 -> 3)."""
    x = df[columns].copy()
    for c in columns:
        if c in SPEC_COLS:
            x[c] = x[c].astype(str).str.removeprefix("Cat").astype(float)
    return x


class SurvivalModel:
    """Imputer + random survival forest, with predict_proba giving the five class probabilities."""

    def __init__(self, columns: list[str], params: dict, seed: int = SEED) -> None:
        self.columns = columns
        self.imputer = SimpleImputer(strategy="median")
        self.rsf = RandomSurvivalForest(random_state=seed, n_jobs=-1, **params)

    def fit(self, df: pd.DataFrame) -> "SurvivalModel":
        x = self.imputer.fit_transform(prepare_x(df, self.columns))
        # Reference spread of each feature in training, used to explain predictions (z-scores).
        q25, q75 = np.nanpercentile(x, [25, 75], axis=0)
        self.ref_median = self.imputer.statistics_
        self.ref_scale = np.where(q75 - q25 > 0, q75 - q25, np.nanstd(x, axis=0) + 1e-9)
        y = Surv.from_arrays(event=df["in_study_repair"].astype(bool), time=df["time_left"])
        self.rsf.fit(x, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        x = self.imputer.transform(prepare_x(df, self.columns))
        surv = self.rsf.predict_survival_function(x, return_array=True)
        return proba_from_survival(surv, self.rsf.unique_times_)

    def unusual_features(self, df: pd.DataFrame, n: int = 3) -> list[list[str]]:
        """For each row, the n features furthest from the training median (in IQR units).

        This says where a truck is unusual, not how much each feature moved the forest's output.
        """
        x = self.imputer.transform(prepare_x(df, self.columns))
        z = (x - self.ref_median) / self.ref_scale
        top = np.argsort(-np.abs(z), axis=1)[:, :n]
        return [[f"{self.columns[j]} {'high' if z[i, j] > 0 else 'low'}" for j in row] for i, row in enumerate(top)]


def main() -> None:
    """Train the forest on train vehicles and score it on validation."""
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("part3-survival")

    columns = top_lgbm_features(N_FEATURES)
    print("loading ...")
    train = load_survival_train()
    val = load_eval("validation")
    print(f"train vehicles {len(train):,} (repaired {int(train.in_study_repair.sum()):,}) | features {len(columns)}")

    model = SurvivalModel(columns, RSF_PARAMS).fit(train)
    proba = model.predict_proba(val)
    y = val["class_label"].to_numpy()
    rep = cost_report(y, predict_min_cost(proba))
    risk = 1 - proba[:, 0]
    print(f"validation: mean predicted risk {risk.mean():.4f} vs actual {np.mean(y > 0):.4f}")
    print("raw:", {k: rep[k] for k in ("total_cost", "recall_1to4", "false_alarms")})
    # Same treatment as the classifiers: one risk factor chosen on validation.
    costs = [total_cost(y, predict_min_cost(scale_risk(proba, f))) for f in RISK_FACTORS]
    factor = float(RISK_FACTORS[int(np.argmin(costs))])
    rep_scaled = cost_report(y, predict_min_cost(scale_risk(proba, factor)))
    print(f"risk x{factor} (chosen on validation):",
          {k: rep_scaled[k] for k in ("total_cost", "recall_1to4", "false_alarms")})

    joblib.dump({"model": model, "columns": columns, "risk_factor": factor, "name": "rsf_survival"},
                MODELS_DIR / "rsf_survival.joblib", compress=3)
    pd.DataFrame(proba, columns=[f"p{k}" for k in range(N_CLASSES)]).assign(
        vehicle_id=val["vehicle_id"].to_numpy(), class_label=y
    ).to_parquet(PROCESSED_DIR / "validation_proba_rsf_survival.parquet", index=False)

    with mlflow.start_run(run_name="rsf_survival"):
        mlflow.log_params({**RSF_PARAMS, "seed": SEED, "n_features": len(columns), "readouts_per_vehicle": 1,
                           "risk_factor": factor})
        mlflow.log_metrics({f"val_raw_{k}": v for k, v in rep.items() if not np.isnan(v)} |
                           {f"val_{k}": v for k, v in rep_scaled.items() if not np.isnan(v)} |
                           {"val_mean_risk_raw": float(risk.mean())})
        mlflow.log_artifact(str(MODELS_DIR / "rsf_survival.joblib"))

    REPORTS_DIR.mkdir(exist_ok=True)
    show = pd.DataFrame([{"decision": "min expected cost", **rep},
                         {"decision": f"min expected cost, risk x{factor} (chosen on validation)", **rep_scaled}])
    (REPORTS_DIR / "part3_rsf.md").write_text("\n".join([
        "# Random survival forest, validation",
        "",
        f"One random readout per train vehicle ({len(train):,} vehicles, censored ones included, times above "
        f"{HORIZON:.0f} censored at {HORIZON:.0f}), top {len(columns)} no-age LightGBM features. "
        f"Mean predicted P(fail within 48) on validation {risk.mean():.4f}, actual {np.mean(y > 0):.4f}.",
        "",
        markdown_table(show.round(4)),
        "",
        "## Confusion matrix, min expected cost (raw)",
        "",
        markdown_table(confusion(y, predict_min_cost(proba)), index=True),
        "",
    ]), encoding="utf-8")


if __name__ == "__main__":
    # Import from the module so pickled SurvivalModel objects refer to src.survival, not __main__.
    from src.survival import main as _main
    _main()
