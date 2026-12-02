"""Model lifecycle: champion–challenger decision, retirement rules, and the fallback ladder."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .metrics import bias, wape

MAX_CATEGORY_REGRESSION = 2.0   # percentage points a challenger may be worse on any category
MAX_ABS_BIAS = 5.0              # percent
MIN_IMPROVEMENT = 0.2           # percentage points of overall WAPE needed to bother switching


@dataclass
class Decision:
    promote: bool
    reasons: list = field(default_factory=list)
    table: pd.DataFrame | None = None


def compare(holdout: pd.DataFrame) -> pd.DataFrame:
    """holdout needs columns: category, actual, champion, challenger. Returns WAPE and bias per segment."""
    rows = []
    for seg, d in [("All", holdout)] + list(holdout.groupby("category")):
        rows.append({"segment": seg,
                     "champion_wape": wape(d["actual"], d["champion"]), "challenger_wape": wape(d["actual"], d["challenger"]),
                     "champion_bias": bias(d["actual"], d["champion"]), "challenger_bias": bias(d["actual"], d["challenger"])})
    out = pd.DataFrame(rows)
    out["change_pts"] = out["challenger_wape"] - out["champion_wape"]
    return out.round(2)


def champion_challenger(holdout: pd.DataFrame, data_checks_passed: bool = True, freeze: bool = False) -> Decision:
    """Automated promotion checks. A person still signs off before the alias moves."""
    t = compare(holdout)
    overall = t[t.segment == "All"].iloc[0]
    reasons, ok = [], True
    if not data_checks_passed:
        ok = False
        reasons.append("Training data failed validation")
    if overall.change_pts > -MIN_IMPROVEMENT:
        ok = False
        reasons.append(f"Overall WAPE not better by {MIN_IMPROVEMENT} pts ({overall.change_pts:+.2f})")
    worse = t[(t.segment != "All") & (t.change_pts > MAX_CATEGORY_REGRESSION)]
    for _, r in worse.iterrows():
        ok = False
        reasons.append(f"{r.segment} worse by {r.change_pts:.1f} pts")
    if abs(overall.challenger_bias) > MAX_ABS_BIAS:
        ok = False
        reasons.append(f"Bias {overall.challenger_bias:+.1f}% outside ±{MAX_ABS_BIAS:.0f}%")
    if freeze:
        ok = False
        reasons.append("Change freeze in effect")
    if ok:
        reasons.append("All automated checks passed: send for sign-off")
    return Decision(ok, reasons, t)


def should_retire(last_used_days: int, beaten_by_baseline: bool, data_source_available: bool, decision_still_exists: bool) -> list[str]:
    """Return the reasons a model should be retired (empty list: keep it)."""
    r = []
    if not decision_still_exists:
        r.append("The business decision it supports no longer exists")
    if beaten_by_baseline:
        r.append("A simple baseline now does as well")
    if not data_source_available:
        r.append("An input data source is gone or no longer allowed")
    if last_used_days > 90:
        r.append("Not used for over 90 days")
    return r


def fallback_forecast(history: pd.DataFrame, champion_fc: pd.DataFrame | None, last_published: pd.DataFrame | None,
                      horizon_dates: list) -> tuple[pd.DataFrame, str]:
    """The fallback ladder: champion → last published table → naive 'same weekday last week'."""
    if champion_fc is not None and len(champion_fc) and champion_fc["forecast_units"].notna().all():
        return champion_fc, "champion"
    if last_published is not None and len(last_published):
        lp = last_published[last_published["date"].isin(horizon_dates)]
        if len(lp) == len(horizon_dates) * history["sku"].nunique():
            return lp, "last_published"
    rows = []
    for sku, h in history.groupby("sku"):
        h = h.set_index("date")["units_sold"]
        for d in horizon_dates:
            src = d - pd.Timedelta(days=7)
            while src not in h.index:
                src -= pd.Timedelta(days=7)
            rows.append({"date": d, "sku": sku, "forecast_units": float(h[src])})
    return pd.DataFrame(rows), "naive"


def naive_is_available(history: pd.DataFrame) -> bool:
    return len(history) > 0 and history["date"].nunique() >= 7 and not np.isnan(history["units_sold"]).all()
