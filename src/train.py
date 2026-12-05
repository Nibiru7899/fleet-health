"""Part 2: train the floor, logistic regression and LightGBM, calibrate, and score on validation.

Run from the project root:  python -m src.train
Writes reports/part2_validation.md, models/*.joblib, validation probabilities in
data/processed/, and one MLflow run per model (tracking store: mlflow.db).
The test set is not touched here.
"""
import os
from dataclasses import dataclass

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import duckdb
import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import PROCESSED_DIR, ROOT
from src.evaluate import N_CLASSES, confusion, cost_report, predict_min_cost, scale_risk, total_cost
from src.features import SPEC_COLS, build_features, last_readout, sensor_columns
from src.labels import build_train_labels

SEED: int = 42
CALIB_FRACTION: float = 0.2   # share of train vehicles held out for early stopping and calibration
CLASS0_KEEP: float = 0.2      # share of class 0 readouts kept for fitting (weight 1 / CLASS0_KEEP)
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
P = PROCESSED_DIR.as_posix()
RISK_FACTORS: np.ndarray = np.round(np.geomspace(0.05, 1.0, 31), 4)  # grid searched on validation


# ---------- data ----------

def load_train() -> pd.DataFrame:
    """Features for every labelled training readout (censored readouts are dropped)."""
    readouts = duckdb.sql(f"SELECT * FROM '{P}/train_operational_readouts.parquet'").df()
    specs = duckdb.sql(f"SELECT * FROM '{P}/train_specifications.parquet'").df()
    tte = duckdb.sql(f"SELECT * FROM '{P}/train_tte.parquet'").df()
    feats = build_features(readouts, specs)
    labels = build_train_labels(readouts, tte)
    # build_features stores time_step as float32, so cast the label keys the same way to join.
    labels["time_step"] = labels["time_step"].astype("float32")
    return feats.merge(labels, on=["vehicle_id", "time_step"], how="inner", validate="one_to_one")


def load_eval(split: str) -> pd.DataFrame:
    """Features of each vehicle's last readout, with its class label."""
    readouts = duckdb.sql(f"SELECT * FROM '{P}/{split}_operational_readouts.parquet'").df()
    specs = duckdb.sql(f"SELECT * FROM '{P}/{split}_specifications.parquet'").df()
    labels = duckdb.sql(f"SELECT * FROM '{P}/{split}_labels.parquet'").df()
    feats = last_readout(build_features(readouts, specs))
    return feats.merge(labels, on="vehicle_id", how="inner", validate="one_to_one")


def split_vehicles(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split train by vehicle (never by row), keeping the repaired share equal in both parts."""
    rng = np.random.default_rng(SEED)
    veh = train.groupby("vehicle_id")["in_study_repair"].first()
    calib_ids: list[int] = []
    for _, ids in veh.groupby(veh):
        ids = ids.index.to_numpy()
        calib_ids += list(rng.choice(ids, size=int(round(len(ids) * CALIB_FRACTION)), replace=False))
    is_calib = train["vehicle_id"].isin(calib_ids)
    return train.loc[~is_calib].reset_index(drop=True), train.loc[is_calib].reset_index(drop=True)


def fit_sample(fit: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Keep all class 1-4 readouts and a random CLASS0_KEEP of class 0, with weights that undo it."""
    rng = np.random.default_rng(SEED)
    keep = (fit["class_label"] > 0) | (rng.random(len(fit)) < CLASS0_KEEP)
    sample = fit.loc[keep].reset_index(drop=True)
    weight = np.where(sample["class_label"] == 0, 1.0 / CLASS0_KEEP, 1.0)
    return sample, weight


def vehicle_weights(df: pd.DataFrame) -> np.ndarray:
    """Weight 1 / (labelled readouts of the vehicle): every vehicle counts once, like validation."""
    return (1.0 / df.groupby("vehicle_id")["vehicle_id"].transform("size")).to_numpy()


# ---------- models ----------

@dataclass
class Model:
    name: str
    columns: list[str]
    estimator: object
    params: dict


def logreg_model() -> Model:
    """Logistic regression on the latest readout only: time_step and the 105 raw sensors."""
    cols = ["time_step"] + sensor_columns()
    params = {"C": 1.0, "max_iter": 2000}
    est = make_pipeline(
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=SEED, **params),
    )
    return Model("logreg_latest", cols, est, params)


def no_age_columns(columns: list[str]) -> list[str]:
    """Drop features that mostly measure age: time_step, n_readouts and the raw cumulative sensors.

    Keeps rates, histogram shares, dt and specs (how the truck is used, not how old it is).
    In train, risk rises with age; in validation it does not (see context.md), so this variant
    tests whether the model generalises better without age.
    """
    age = {"time_step", "n_readouts", *sensor_columns()}
    return [c for c in columns if c not in age]


def lgbm_model(columns: list[str], name: str = "lightgbm_history") -> Model:
    """LightGBM on the given features (default: raw readout, change rates, histogram shares, specs)."""
    params = {
        "objective": "multiclass", "n_estimators": 3000, "learning_rate": 0.03,
        "num_leaves": 31, "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
        "colsample_bytree": 0.5, "reg_lambda": 1.0,
    }
    est = lgb.LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, **params)
    return Model(name, columns, est, params)


def train_one(model: Model, sample: pd.DataFrame, w: np.ndarray, calib: pd.DataFrame,
              w_calib: np.ndarray) -> tuple[object, object]:
    """Fit on the fit sample, then calibrate (sigmoid per class) on the held-out vehicles."""
    X, y = sample[model.columns], sample["class_label"]
    Xc, yc = calib[model.columns], calib["class_label"]
    if isinstance(model.estimator, lgb.LGBMClassifier):
        model.estimator.fit(
            X, y, sample_weight=w, eval_set=[(Xc, yc)], eval_sample_weight=[w_calib],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        model.params["best_iteration"] = model.estimator.best_iteration_
    else:
        model.estimator.fit(X, y, logisticregression__sample_weight=w)
    calibrated = CalibratedClassifierCV(FrozenEstimator(model.estimator), method="sigmoid")
    calibrated.fit(Xc, yc, sample_weight=w_calib)
    return model.estimator, calibrated


# ---------- evaluation ----------

def evaluate_rows(name: str, y: np.ndarray, proba: np.ndarray | None) -> list[dict]:
    """Rows for the validation table: argmax and lowest-expected-cost decisions."""
    if proba is None:  # the floor: always class 0
        return [{"model": name, "decision": "always 0", **cost_report(y, np.zeros_like(y))}]
    rows = []
    for decision, pred in (("argmax", proba.argmax(1)), ("min expected cost", predict_min_cost(proba))):
        rows.append({"model": name, "decision": decision, "log_loss": log_loss(y, proba, labels=range(N_CLASSES)),
                     **cost_report(y, pred)})
    return rows


def markdown_table(df: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a GitHub markdown table (avoids an extra dependency)."""
    if index:
        df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_report(table: pd.DataFrame, confusions: dict[str, pd.DataFrame], n_val: int) -> None:
    """Markdown report with the cost table and the confusion matrix of each min-cost model."""
    REPORTS_DIR.mkdir(exist_ok=True)
    show = table.copy()
    for c in ("recall_1to4", "accuracy", "recall_c1", "recall_c2", "recall_c3", "recall_c4"):
        show[c] = (100 * show[c]).round(1)
    show["log_loss"] = show["log_loss"].round(4)
    show["total_cost"] = show["total_cost"].astype(int)
    cols = ["model", "decision", "total_cost", "recall_1to4", "caught_1to4", "n_1to4", "false_alarms",
            "recall_c1", "recall_c2", "recall_c3", "recall_c4", "accuracy", "log_loss"]
    lines = [
        "# Part 2: validation results",
        "",
        f"Validation set: {n_val:,} vehicles, scored at each vehicle's last readout. "
        "Costs are this project's assumptions (context.md). Recall and accuracy in %.",
        "Calibrated probabilities except where the model name ends in `(raw)`.",
        "",
        markdown_table(show[cols]),
        "",
    ]
    for name, cm in confusions.items():
        lines += [f"## Confusion matrix: {name} (calibrated, min expected cost)", "", markdown_table(cm, index=True), ""]
    (REPORTS_DIR / "part2_validation.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Train every model, log to MLflow, write the validation table."""
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("part2-models")
    MODELS_DIR.mkdir(exist_ok=True)

    print("loading and building features ...")
    train = load_train()
    val = load_eval("validation")
    fit, calib = split_vehicles(train)
    sample, w = fit_sample(fit)
    w_calib = vehicle_weights(calib)
    y_val = val["class_label"].to_numpy()
    print(f"train readouts {len(train):,} | fit sample {len(sample):,} | calib {len(calib):,} "
          f"({calib.vehicle_id.nunique():,} vehicles) | validation {len(val):,} vehicles")

    rows = evaluate_rows("floor", y_val, None)
    with mlflow.start_run(run_name="floor"):
        mlflow.log_metrics({k: v for k, v in rows[0].items() if isinstance(v, (int, float))})

    feature_cols = [c for c in train.columns
                    if c not in ("vehicle_id", "time_left", "in_study_repair", "class_label")]
    confusions = {}
    for model in (logreg_model(), lgbm_model(feature_cols),
                  lgbm_model(no_age_columns(feature_cols), name="lightgbm_no_age")):
        print(f"training {model.name} on {len(model.columns)} features ...")
        raw, calibrated = train_one(model, sample, w, calib, w_calib)
        proba_raw = raw.predict_proba(val[model.columns])
        proba = calibrated.predict_proba(val[model.columns])
        model_rows = evaluate_rows(f"{model.name} (raw)", y_val, proba_raw) + evaluate_rows(model.name, y_val, proba)
        # One scalar that lowers the failure probabilities, chosen on validation (see context.md:
        # validation is scored late in each vehicle's life, where training labels overstate risk).
        costs = [total_cost(y_val, predict_min_cost(scale_risk(proba, f))) for f in RISK_FACTORS]
        factor = float(RISK_FACTORS[int(np.argmin(costs))])
        scaled = scale_risk(proba, factor)
        tuned = evaluate_rows(model.name, y_val, scaled)[1]
        tuned["decision"] = f"min expected cost, risk x{factor} (chosen on validation)"
        model_rows.append(tuned)
        rows += model_rows
        confusions[model.name] = confusion(y_val, predict_min_cost(proba))
        confusions[f"{model.name}, risk x{factor}"] = confusion(y_val, predict_min_cost(scaled))

        joblib.dump({"model": calibrated, "columns": model.columns, "risk_factor": factor, "name": model.name},
                    MODELS_DIR / f"{model.name}.joblib")
        pd.DataFrame(proba, columns=[f"p{k}" for k in range(N_CLASSES)]).assign(
            vehicle_id=val["vehicle_id"].to_numpy(), class_label=y_val
        ).to_parquet(PROCESSED_DIR / f"validation_proba_{model.name}.parquet", index=False)

        with mlflow.start_run(run_name=model.name):
            mlflow.log_params({**model.params, "seed": SEED, "n_features": len(model.columns),
                               "calib_fraction": CALIB_FRACTION, "class0_keep": CLASS0_KEEP,
                               "calibration": "sigmoid", "risk_factor": factor})
            best = model_rows[-1]  # calibrated, risk factor chosen on validation, min expected cost
            mlflow.log_metrics({f"val_{k}": v for k, v in best.items() if isinstance(v, (int, float))
                                and not np.isnan(v)})
            mlflow.log_artifact(str(MODELS_DIR / f"{model.name}.joblib"))

    table = pd.DataFrame(rows)
    write_report(table, confusions, len(val))
    print(table[["model", "decision", "total_cost", "recall_1to4", "false_alarms"]].to_string(index=False))


if __name__ == "__main__":
    main()
