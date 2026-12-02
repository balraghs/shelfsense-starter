"""Integration test: train, log, register, promote by alias and load back, using a real MLflow store.

Runs against a temporary local SQLite store, so it needs no Databricks account. The same helper
code runs on Databricks with mlflow.set_registry_uri("databricks-uc").
"""
import pytest

mlflow = pytest.importorskip("mlflow")

from shelfsense.model import forecast_with, error_spread, train_and_evaluate  # noqa: E402
from shelfsense import registry  # noqa: E402


@pytest.fixture()
def local_mlflow(tmp_path):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    mlflow.set_experiment("shelfsense-test")
    yield
    mlflow.set_tracking_uri(None)


def test_register_promote_load_and_rollback(local_mlflow, sales):
    name = "shelfsense_forecaster"
    r1 = train_and_evaluate(sales, params={"max_iter": 60, "learning_rate": 0.1, "max_leaf_nodes": 15})
    _, v1 = registry.log_and_register(r1, sales, name)
    registry.set_alias(name, "champion", v1)
    r2 = train_and_evaluate(sales, params={"max_iter": 120, "learning_rate": 0.1, "max_leaf_nodes": 31})
    _, v2 = registry.log_and_register(r2, sales, name)
    registry.set_alias(name, "challenger", v2)
    assert (v1, v2) == (1, 2)

    # promote, then load what serving would load
    registry.set_alias(name, "champion", v2)
    model = registry.load(name, "champion")
    fc = forecast_with(model, r2.sku_codes, error_spread(r2), sales)
    assert len(fc) == 70 and (fc["forecast_units"] >= 0).all()

    # rollback is just moving the alias back
    registry.set_alias(name, "champion", v1)
    assert registry.version_for(name, "champion") == 1
