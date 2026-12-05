"""Prefect flows: the training pipeline and drift monitoring.

Run from the project root (Prefect starts a temporary local server by itself):
    python -m flows.pipeline train      # ingest -> checks -> train -> survival -> registry -> fleet snapshot -> ui summary
    python -m flows.pipeline monitor    # drift checks (simulated arrivals and injected drift)
"""
import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from prefect import flow, get_run_logger, task


@task(retries=1)
def ingest() -> None:
    from src.ingest import ingest as run
    run()


@task
def check_data() -> dict:
    from src.checks import check_all
    return check_all()


@task
def train_classifiers() -> None:
    from src.train import main
    main()


@task
def train_survival() -> None:
    from src.survival import main
    main()


@task
def update_registry() -> str:
    from src.registry import bootstrap, client
    return bootstrap(client())


@task
def fleet_snapshot() -> int:
    from src.predict import write_fleet_snapshot
    return len(write_fleet_snapshot())


@task
def ui_summary() -> bool:
    """Refresh the UI's evidence numbers (needs the one-time test report)."""
    from src.summary import TEST_REPORT, write_summary
    if not TEST_REPORT.exists():
        return False
    write_summary()
    return True


@flow(name="fleet-health-training")
def training_pipeline(skip_ingest: bool = False) -> str:
    """Rebuild the data, check it, retrain all models, update the registry and the fleet snapshot."""
    log = get_run_logger()
    if not skip_ingest:
        ingest()
    log.info("data checks passed: %s", check_data())
    train_classifiers()
    train_survival()
    decision = update_registry()
    log.info("registry: %s", decision)
    log.info("fleet snapshot: %s vehicles", fleet_snapshot())
    log.info("ui summary written: %s", ui_summary())
    return decision


@task
def drift_checks():
    from src.drift import run_all
    return run_all()


@flow(name="fleet-health-monitoring")
def monitoring() -> list[dict]:
    """Drift checks. An alert on new arrivals is logged as a warning (a real system would page someone
    and consider `python -m src.registry rollback` if live performance drops)."""
    log = get_run_logger()
    table = drift_checks()
    for row in table.to_dict("records"):
        level = log.warning if row["alert"] else log.info
        level("%s: drift share %.2f (%d features)", row["comparison"], row["drift_share"], row["n_drifted"])
    return table.drop(columns="drifted").to_dict("records")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "monitor"
    if cmd == "train":
        training_pipeline(skip_ingest="--skip-ingest" in sys.argv)
    elif cmd == "monitor":
        monitoring()
    else:
        raise SystemExit(__doc__)
