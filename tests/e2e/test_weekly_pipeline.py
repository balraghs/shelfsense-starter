"""End-to-end test: the whole weekly ShelfSense loop on a small dataset, in one go.

messy feed → clean → validate → train → release gate → register champion → forecast
→ monitor drift and accuracy → champion–challenger decision.
"""
import pytest

mlflow = pytest.importorskip("mlflow")

import pandas as pd  # noqa: E402

from shelfsense import registry  # noqa: E402
from shelfsense.data import generate_sales, prepare, validate_sales  # noqa: E402
from shelfsense.features import FEATURES, build_features  # noqa: E402
from shelfsense.lifecycle import champion_challenger  # noqa: E402
from shelfsense.model import error_spread, forecast_with, train_and_evaluate  # noqa: E402
from shelfsense.monitoring import accuracy_report, feature_drift, simulate_shift  # noqa: E402
from shelfsense.profiling import clean, make_dirty  # noqa: E402

FAST = {"max_iter": 80, "learning_rate": 0.1, "max_leaf_nodes": 15}


@pytest.mark.e2e
def test_weekly_loop_end_to_end(tmp_path):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    mlflow.set_experiment("e2e")
    name = "shelfsense_forecaster"

    # 1. ingest a messy feed and clean it
    truth = prepare(generate_sales(days=300, end_date="2026-10-31", seed=11))
    cleaned, log = clean(make_dirty(truth))
    assert validate_sales(cleaned) == [] and log["rows"].sum() > 0

    # 2. train the champion on data up to September, pass the gate, register it
    hist = cleaned[cleaned["date"] < "2026-10-01"]
    champ = train_and_evaluate(hist, params=FAST)
    assert champ.passes_gate
    _, v1 = registry.log_and_register(champ, hist, name)
    registry.set_alias(name, "champion", v1)

    # 3. October happens, with drift; forecast with the registered champion
    october = simulate_shift(cleaned, start="2026-10-01")
    model = registry.load(name, "champion")
    feats = build_features(october, champ.sku_codes)
    oct_rows = feats[feats["date"] >= "2026-10-01"].dropna(subset=FEATURES)
    scored = oct_rows[["date", "sku", "category"]].assign(actual=oct_rows["units_sold"].values,
                                                           forecast=model.predict(oct_rows[FEATURES]).clip(0))
    fc = forecast_with(model, champ.sku_codes, error_spread(champ), october)
    assert len(fc) == 70

    # 4. monitoring sees the price drift and reports accuracy per category
    ref = feats[(feats["date"] < "2026-10-01") & (feats["date"] >= "2026-07-01")].dropna(subset=FEATURES)
    drift = feature_drift(ref, oct_rows, features=["unit_price", "lag_7"], by=None)
    assert drift.set_index("feature").loc["unit_price", "status"] == "alert"
    acc = accuracy_report(scored)
    assert set(acc["segment"]) >= {"All", "Dairy"}

    # 5. retrain a challenger on all data and run the champion–challenger checks
    chall = train_and_evaluate(october, params=FAST)
    h = chall.holdout.rename(columns={"predicted": "challenger"})
    h["champion"] = model.predict(build_features(october, champ.sku_codes).set_index(["date", "sku"])
                                  .loc[list(zip(h["date"], h["sku"])), FEATURES]).clip(0)
    decision = champion_challenger(h)
    assert decision.table is not None and decision.reasons
    if decision.promote:
        _, v2 = registry.log_and_register(chall, october, name)
        registry.set_alias(name, "champion", v2)
    assert registry.version_for(name, "champion") in (1, 2)
    mlflow.set_tracking_uri(None)
    assert isinstance(pd.Timestamp("2026-10-01"), pd.Timestamp)
