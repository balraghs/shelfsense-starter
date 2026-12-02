"""Model monitoring: drift, accuracy on matured forecasts, and a degradation simulation.

Used by notebooks/05_monitoring.py, the Part 3 slides and tests/test_monitoring.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURES, TARGET, build_features
from .metrics import bias, wape

PSI_WARN, PSI_ALERT = 0.1, 0.2       # common rules of thumb for population stability index
WAPE_ALERT = 20.0                    # same threshold as the release gate
DRIFT_FEATURES = ["lag_7", "roll_mean_28", "unit_price", "promo"]


def psi(reference, current, bins: int = 10) -> float:
    """Population stability index: how far the distribution of `current` has moved from `reference`."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant or binary feature: compare category shares instead
        cats = np.union1d(np.unique(reference), np.unique(current))
        e = np.array([(reference == c).mean() for c in cats]) + 1e-4
        a = np.array([(current == c).mean() for c in cats]) + 1e-4
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(reference, edges)[0] / len(reference) + 1e-4
        a = np.histogram(current, edges)[0] / len(current) + 1e-4
    return float(np.sum((a - e) * np.log(a / e)))


def drift_status(value: float) -> str:
    if np.isnan(value):
        return "no data"
    return "alert" if value > PSI_ALERT else ("watch" if value > PSI_WARN else "ok")


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, features=None, by: str | None = "category") -> pd.DataFrame:
    """PSI for each feature (and optionally each category) between a reference and a current window."""
    features = features or DRIFT_FEATURES
    groups = [("All", reference, current)]
    if by:
        groups += [(g, reference[reference[by] == g], current[current[by] == g]) for g in sorted(reference[by].unique())]
    rows = []
    for name, r, c in groups:
        for f in features:
            v = psi(r[f], c[f])
            rows.append({"segment": name, "feature": f, "psi": round(v, 3), "status": drift_status(v)})
    return pd.DataFrame(rows)


def accuracy_report(scored: pd.DataFrame, by: str = "category") -> pd.DataFrame:
    """WAPE and bias on forecasts whose actual sales have arrived ('matured')."""
    m = scored.dropna(subset=["actual"])
    rows = [{"segment": "All", "wape": wape(m["actual"], m["forecast"]), "bias": bias(m["actual"], m["forecast"]), "rows": len(m)}]
    for g, d in m.groupby(by):
        rows.append({"segment": g, "wape": wape(d["actual"], d["forecast"]), "bias": bias(d["actual"], d["forecast"]), "rows": len(d)})
    out = pd.DataFrame(rows)
    out["status"] = np.where(out["wape"] > WAPE_ALERT, "alert", "ok")
    return out.round(2)


def simulate_shift(df: pd.DataFrame, start: str = "2026-07-01", seed: int = 3) -> pd.DataFrame:
    """Apply realistic changes after `start` so a static model degrades.

    * Concept drift: promotions lift units by ~5% instead of ~25% (shoppers now get discounts every day).
    * Data drift: dairy demand falls by up to 40% over six weeks as a quick-commerce channel takes volume;
      snacks run 20% hotter and list prices rise 8% (inflation), changing the price distribution.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    after = out["date"] >= pd.Timestamp(start)
    days = (out["date"] - pd.Timestamp(start)).dt.days.clip(lower=0)
    ramp = np.minimum(days / 42, 1.0)
    promo = after & (out["promo"] == 1)
    out.loc[promo, "units_sold"] = out.loc[promo, "units_sold"] / 1.25 * 1.05
    dairy = after & (out["category"] == "Dairy")
    out.loc[dairy, "units_sold"] = out.loc[dairy, "units_sold"] * (1 - 0.40 * ramp[dairy])
    snacks = after & (out["category"] == "Snacks")
    out.loc[snacks, "units_sold"] = out.loc[snacks, "units_sold"] * 1.20
    out.loc[after, "unit_price"] = (out.loc[after, "unit_price"] * 1.08).round(2)
    out.loc[after, "units_sold"] = (out.loc[after, "units_sold"] * rng.normal(1, 0.02, after.sum())).round()
    out["revenue"] = out["units_sold"] * out["unit_price"]
    return out


def backtest_policies(df: pd.DataFrame, train_fn, start: str = "2026-07-01", weeks: int = 17,
                      trigger_wape: float = 18.0, trigger_psi: float = 0.3) -> pd.DataFrame:
    """Score week by week under three retraining policies: never, weekly schedule, and triggered.

    `train_fn(history) -> (model, sku_codes)`. A forecast for week w uses only data before week w.
    The triggered policy retrains when, in the previous week, any category's matured WAPE exceeded
    `trigger_wape` or the PSI of last week's sales (lag_7) exceeded `trigger_psi`.
    """
    feats_all = None
    t0 = pd.Timestamp(start)
    models = {}
    base_model, codes = train_fn(df[df["date"] < t0])
    feats_all = build_features(df, codes)
    models = {"never": base_model, "weekly": base_model, "triggered": base_model}
    rows, last_wape, last_psi = [], {"triggered": 0.0}, 0.0
    for w in range(weeks):
        ws, we = t0 + pd.Timedelta(days=7 * w), t0 + pd.Timedelta(days=7 * (w + 1))
        hist = df[df["date"] < ws]
        retrained = {"weekly": False, "triggered": False}
        if w > 0:
            models["weekly"], _ = train_fn(hist)
            retrained["weekly"] = True
            if last_wape["triggered"] > trigger_wape or last_psi > trigger_psi:
                models["triggered"], _ = train_fn(hist)
                retrained["triggered"] = True
        wk = feats_all[(feats_all["date"] >= ws) & (feats_all["date"] < we)].dropna(subset=FEATURES)
        ref = feats_all[(feats_all["date"] < t0) & (feats_all["date"] >= t0 - pd.Timedelta(days=90))]
        row = {"week": w + 1, "week_start": ws.date().isoformat(),
               "psi_lag_7": psi(ref["lag_7"], wk["lag_7"]), "psi_unit_price": psi(ref["unit_price"], wk["unit_price"])}
        for name, m in models.items():
            pred = np.clip(m.predict(wk[FEATURES]), 0, None)
            row[f"wape_{name}"] = wape(wk[TARGET], pred)
            row[f"dairy_wape_{name}"] = wape(wk.loc[wk.category == "Dairy", TARGET], pred[(wk.category == "Dairy").values])
        cat_w = [wape(wk.loc[wk.category == c, TARGET], np.clip(models["triggered"].predict(wk.loc[wk.category == c, FEATURES]), 0, None))
                 for c in wk["category"].unique()]
        row["max_cat_wape_triggered"] = max(cat_w)
        row["retrained_triggered"] = retrained["triggered"]
        last_wape["triggered"] = max(cat_w)
        last_psi = row["psi_lag_7"]
        rows.append(row)
    return pd.DataFrame(rows)
