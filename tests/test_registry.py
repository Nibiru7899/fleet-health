"""Registry: promote and roll back champion/challenger aliases, on a throwaway MLflow store."""
import joblib
import pytest

from src import registry


@pytest.fixture()
def c(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keep MLflow's artifact folder inside tmp_path
    return registry.client(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")


def test_promote_and_rollback(c, tmp_path) -> None:
    files = []
    for name in ("a", "b"):
        f = tmp_path / f"{name}.joblib"
        joblib.dump({"name": name}, f)
        files.append(f)
    v1 = registry.register(c, files[0], {"val_total_cost": 2.0})
    v2 = registry.register(c, files[1], {"val_total_cost": 1.0})

    registry.promote(c, v1)
    assert registry.alias_version(c, registry.CHAMPION) == v1
    registry.promote(c, v2)
    assert registry.alias_version(c, registry.CHAMPION) == v2

    dest = registry.export_champion(c, tmp_path / "champion.joblib")
    assert joblib.load(dest)["name"] == f"b v{v2}"

    assert registry.rollback(c) == v1
    assert registry.alias_version(c, registry.CHAMPION) == v1
    assert registry.alias_version(c, registry.CHALLENGER) == v2
    assert joblib.load(registry.export_champion(c, tmp_path / "champion.joblib"))["name"] == f"a v{v1}"
