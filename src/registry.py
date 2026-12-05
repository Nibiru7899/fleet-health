"""MLflow model registry: register models, set champion/challenger aliases, promote, roll back.

The registered model "fleet-health" holds versions. Each version stores the joblib file the
API loads. The alias "champion" marks the served version, "challenger" the next candidate.
Rolling back moves "champion" to the version that held it before the last promotion.
`export_champion()` copies the champion's file to models/champion.joblib for the API.

Run from the project root:
    python -m src.registry bootstrap       # register the Part 3 models, champion = lowest validation cost
    python -m src.registry status
    python -m src.registry promote <version>
    python -m src.registry rollback
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
from mlflow import MlflowClient

from src.config import ROOT

MODEL_NAME = "fleet-health"
CHAMPION, CHALLENGER = "champion", "challenger"
PREVIOUS_TAG = "previous_champion_version"
MODELS_DIR = ROOT / "models"
CHAMPION_FILE = MODELS_DIR / "champion.joblib"


def client(tracking_uri: str | None = None) -> MlflowClient:
    """MLflow client on the project's tracking store (sqlite file mlflow.db by default)."""
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    return MlflowClient(uri)


def register(c: MlflowClient, joblib_path: Path, metrics: dict[str, float], description: str = "") -> str:
    """Log the joblib file in a run and register it as a new version. Returns the version number."""
    try:
        c.get_registered_model(MODEL_NAME)
    except mlflow.exceptions.MlflowException:
        c.create_registered_model(MODEL_NAME, description="Cost-based failure-class model for SCANIA Component X")
    mlflow.set_experiment("registry")
    with mlflow.start_run(run_name=f"register {joblib_path.stem}") as run:
        mlflow.log_metrics(metrics)
        mlflow.log_param("file", joblib_path.name)
        mlflow.log_artifact(str(joblib_path), artifact_path="model")
    mv = c.create_model_version(MODEL_NAME, source=f"{run.info.artifact_uri}/model", run_id=run.info.run_id,
                                description=description, tags={"file": joblib_path.name})
    return str(mv.version)


def alias_version(c: MlflowClient, alias: str) -> str | None:
    """Version number holding an alias, or None."""
    try:
        return str(c.get_model_version_by_alias(MODEL_NAME, alias).version)
    except mlflow.exceptions.MlflowException:
        return None


def promote(c: MlflowClient, version: str) -> None:
    """Make `version` the champion, remembering the old champion so we can roll back."""
    old = alias_version(c, CHAMPION)
    if old == str(version):
        return
    if old is not None:
        c.set_registered_model_tag(MODEL_NAME, PREVIOUS_TAG, old)
    c.set_registered_model_alias(MODEL_NAME, CHAMPION, str(version))
    if alias_version(c, CHALLENGER) == str(version):
        c.delete_registered_model_alias(MODEL_NAME, CHALLENGER)


def rollback(c: MlflowClient) -> str:
    """Move the champion alias back to the previous champion. Returns the version now serving."""
    prev = c.get_registered_model(MODEL_NAME).tags.get(PREVIOUS_TAG)
    if prev is None:
        raise RuntimeError("no previous champion recorded: nothing to roll back to")
    current = alias_version(c, CHAMPION)
    c.set_registered_model_alias(MODEL_NAME, CHAMPION, prev)
    if current is not None:
        c.set_registered_model_tag(MODEL_NAME, PREVIOUS_TAG, current)
        c.set_registered_model_alias(MODEL_NAME, CHALLENGER, current)
    return prev


def export_champion(c: MlflowClient, dest: Path = CHAMPION_FILE) -> Path:
    """Copy the champion version's joblib file to `dest` (what the API loads)."""
    mv = c.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=mv.source, dst_path=tmp))
        src = next(local.glob("*.joblib"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        saved = joblib.load(src)
        if isinstance(saved, dict):  # record what is serving, e.g. "lightgbm_no_age v1"
            saved["name"] = f"{mv.tags.get('file', src.name).removesuffix('.joblib')} v{mv.version}"
            joblib.dump(saved, dest, compress=3)
        else:
            shutil.copyfile(src, dest)
    return dest


def status(c: MlflowClient) -> str:
    """One line per version with its aliases and validation cost."""
    lines = []
    for mv in sorted(c.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda m: int(m.version)):
        cost = c.get_run(mv.run_id).data.metrics.get("val_total_cost")
        aliases = list(c.get_model_version(MODEL_NAME, mv.version).aliases)  # search results omit aliases
        lines.append(f"v{mv.version}  {mv.tags.get('file', ''):<26} val_total_cost={cost}  aliases={aliases}")
    return "\n".join(lines) or "no versions"


def bootstrap(c: MlflowClient) -> str:
    """Register the newly trained candidates and decide who serves.

    The best new candidate (lowest validation total cost) becomes champion only if it beats the
    current champion's validation cost; otherwise it becomes challenger and the champion stays.
    With no champion yet, the best candidate is promoted. Returns a one-line decision.
    """
    import joblib
    import numpy as np
    import pandas as pd

    from src.config import PROCESSED_DIR
    from src.evaluate import cost_report, predict_min_cost, scale_risk

    candidates = []
    for name in ("lightgbm_no_age", "rsf_survival"):
        saved = joblib.load(MODELS_DIR / f"{name}.joblib")
        d = pd.read_parquet(PROCESSED_DIR / f"validation_proba_{name}.parquet")
        proba = scale_risk(d[[f"p{k}" for k in range(5)]].to_numpy(), saved.get("risk_factor", 1.0))
        rep = cost_report(d["class_label"].to_numpy(), predict_min_cost(proba))
        metrics = {f"val_{k}": float(v) for k, v in rep.items() if not np.isnan(v)}
        version = register(c, MODELS_DIR / f"{name}.joblib", metrics,
                           description=f"{name}, risk factor {saved.get('risk_factor', 1.0)} chosen on validation")
        candidates.append((rep["total_cost"], version, name))
    candidates.sort()
    best_cost, best_version, best_name = candidates[0]
    current = alias_version(c, CHAMPION)
    current_cost = None if current is None else         c.get_run(c.get_model_version(MODEL_NAME, current).run_id).data.metrics.get("val_total_cost")
    if current_cost is None or best_cost < current_cost:
        promote(c, best_version)
        c.set_registered_model_alias(MODEL_NAME, CHALLENGER, candidates[1][1])
        decision = f"promoted v{best_version} ({best_name}, val cost {best_cost:,.0f}) to champion"
    else:
        # Challenger: the best new candidate of a different model type than the champion
        # (a retrained copy of the champion tells us nothing new).
        champ_file = c.get_model_version(MODEL_NAME, current).tags.get("file", "")
        others = [cand for cand in candidates if f"{cand[2]}.joblib" != champ_file] or candidates
        ch_cost, ch_version, ch_name = others[0]
        c.set_registered_model_alias(MODEL_NAME, CHALLENGER, ch_version)
        decision = (f"kept champion v{current} (val cost {current_cost:,.0f}); "
                    f"v{ch_version} ({ch_name}, {ch_cost:,.0f}) is challenger")
    export_champion(c)
    return decision


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    cl = client()
    if cmd == "bootstrap":
        print(bootstrap(cl))
    elif cmd == "promote":
        promote(cl, sys.argv[2])
        export_champion(cl)
    elif cmd == "rollback":
        print(f"champion is now v{rollback(cl)}")
        export_champion(cl)
    elif cmd != "status":
        raise SystemExit(__doc__)
    print(status(cl))
