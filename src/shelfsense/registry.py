"""Thin MLflow helpers shared by notebooks and tests: log, register, promote, load by alias.

Works with Databricks Unity Catalog (registry_uri='databricks-uc') and with a local
SQLite MLflow store, which is what the integration tests use.
"""
from __future__ import annotations

import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature

from .features import FEATURES, build_features

TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def log_and_register(result, sales, model_name: str, run_name: str = "shelfsense-hgb", data_version=None):
    """Log a TrainResult to MLflow and register it. Returns (run_id, model_version)."""
    X = build_features(sales, result.sku_codes).dropna(subset=FEATURES)[FEATURES].tail(50)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(result.params)
        if data_version is not None:
            mlflow.log_param("data_version", data_version)
        mlflow.log_metrics({"wape": result.metrics["WAPE %"], "bias": result.metrics["Bias %"],
                            "baseline_wape": result.baseline_metrics["WAPE %"], "passes_gate": int(result.passes_gate)})
        mlflow.log_dict(result.sku_codes, "sku_codes.json")
        X = X.astype("float64")  # integer columns can't hold missing values at inference time
        kwargs = dict(name="model", signature=infer_signature(X, result.model.predict(X)), input_example=X.head(3))
        try:
            # Recent MLflow saves scikit-learn models with skops and refuses unknown types unless trusted.
            info = mlflow.sklearn.log_model(result.model, skops_trusted_types=TRUSTED_TYPES, **kwargs)
        except TypeError:  # older MLflow without the skops option
            info = mlflow.sklearn.log_model(result.model, **kwargs)
    mv = mlflow.register_model(info.model_uri, model_name)
    return run.info.run_id, int(mv.version)


def set_alias(model_name: str, alias: str, version: int) -> None:
    MlflowClient().set_registered_model_alias(model_name, alias, version)


def version_for(model_name: str, alias: str):
    try:
        return int(MlflowClient().get_model_version_by_alias(model_name, alias).version)
    except Exception:
        return None


def load(model_name: str, alias: str = "champion"):
    return mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
