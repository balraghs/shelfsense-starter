"""Unit tests for drift and accuracy monitoring."""
import numpy as np
import pandas as pd

from shelfsense.features import build_features
from shelfsense.monitoring import PSI_ALERT, accuracy_report, drift_status, feature_drift, psi, simulate_shift


def test_psi_is_zero_for_same_distribution():
    x = np.random.default_rng(0).normal(100, 10, 5000)
    assert psi(x, x) < 0.01


def test_psi_flags_a_shifted_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(100, 10, 5000), rng.normal(130, 10, 5000)) > PSI_ALERT


def test_psi_handles_binary_features():
    assert psi(np.array([0] * 92 + [1] * 8), np.array([0] * 50 + [1] * 50)) > PSI_ALERT


def test_drift_status_thresholds():
    assert drift_status(0.05) == "ok" and drift_status(0.15) == "watch" and drift_status(0.4) == "alert"


def test_feature_drift_detects_price_inflation(sales):
    shifted = simulate_shift(sales, start="2026-08-01")
    f = build_features(shifted)
    ref = f[(f.date < "2026-08-01") & (f.date >= "2026-05-01")]
    cur = f[f.date >= "2026-09-01"]
    d = feature_drift(ref, cur, features=["unit_price"], by=None)
    assert d.loc[0, "status"] == "alert"


def test_accuracy_report_flags_bad_segment():
    scored = pd.DataFrame({"category": ["A"] * 4 + ["B"] * 4, "actual": [100] * 8,
                           "forecast": [100, 100, 100, 100, 50, 50, 50, 50]})
    r = accuracy_report(scored).set_index("segment")
    assert r.loc["A", "status"] == "ok" and r.loc["B", "status"] == "alert"
