"""Exploratory data analysis helpers: inject realistic data problems, profile a table, clean it.

Used by notebooks/00_eda_profiling.py and the Sprint Zero slides.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = ["units_sold", "unit_price", "revenue"]


def make_dirty(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Return a copy of clean sales data with the problems real ERP and distributor feeds have."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    n = len(out)

    def pick(k):
        return rng.choice(n, size=k, replace=False)

    out.loc[pick(140), "units_sold"] = np.nan                     # feed gaps
    out.loc[pick(60), "unit_price"] = np.nan                      # missing prices
    out.loc[pick(12), "units_sold"] = -out.loc[pick(12), "units_sold"].abs().values  # returns keyed as negatives
    big = pick(18)
    out.loc[big, "units_sold"] = out.loc[big, "units_sold"] * 10  # case vs unit entry errors
    out.loc[pick(25), "unit_price"] = 0.0                         # free samples keyed as sales
    cat_idx = pick(90)
    out.loc[cat_idx, "category"] = out.loc[cat_idx, "category"].str.lower() + " "  # inconsistent labels
    dup = out.iloc[pick(45)]
    out = pd.concat([out, dup], ignore_index=True)                # double-loaded rows
    # a 3-day outage where one distributor sent zeros for dairy
    d = pd.to_datetime(out["date"])
    outage = (out["category"].str.strip().str.title() == "Dairy") & d.between("2026-07-14", "2026-07-16")
    out.loc[outage, "units_sold"] = 0
    out["revenue"] = out["units_sold"] * out["unit_price"]
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, missing, distinct values and summary statistics."""
    rows = []
    for c in df.columns:
        s = df[c]
        num = pd.api.types.is_numeric_dtype(s)
        row = {
            "column": c,
            "type": "number" if num else "text",
            "missing": int(s.isna().sum()),
            "missing_pct": round(s.isna().mean() * 100, 2),
            "distinct": int(s.nunique(dropna=True)),
        }
        if num:
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            row.update({
                "min": s.min(), "p25": q1, "median": s.median(), "mean": s.mean(), "p75": q3, "max": s.max(),
                "std": s.std(), "skew": s.skew(), "zeros": int((s == 0).sum()), "negatives": int((s < 0).sum()),
                "outliers_iqr": int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum()),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def overview(df: pd.DataFrame) -> dict:
    d = pd.to_datetime(df["date"], errors="coerce")
    return {
        "rows": len(df), "columns": df.shape[1], "skus": df["sku"].nunique(),
        "categories_raw": int(df["category"].nunique()),
        "first_date": d.min().date().isoformat(), "last_date": d.max().date().isoformat(),
        "missing_cells_pct": round(df.isna().mean().mean() * 100, 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_keys": int(df.duplicated(subset=["date", "sku"]).sum()),
    }


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply documented cleaning rules. Returns (clean data, log of what each rule changed)."""
    log = []
    out = df.copy()

    def note(rule, action, n):
        log.append({"rule": rule, "action": action, "rows": int(n)})

    n = out.duplicated().sum()
    out = out.drop_duplicates()
    note("Exact duplicate rows", "Drop", n)

    cat = out["category"].str.strip().str.title()
    note("Category labels with case or spaces", "Standardise", (cat != out["category"]).sum())
    out["category"] = cat

    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["sku", "date"])

    neg = out["units_sold"] < 0
    note("Negative units (returns)", "Set to missing, then fill", neg.sum())
    out.loc[neg, "units_sold"] = np.nan

    zero_price = out["unit_price"] <= 0
    note("Zero price (free samples)", "Set to missing, then fill", zero_price.sum())
    out.loc[zero_price, "unit_price"] = np.nan

    # outage: a whole category at zero on the same day is a feed failure, not demand
    day_cat = out.groupby(["date", "category"])["units_sold"].transform("sum")
    outage = day_cat == 0
    note("Category-wide zero days (feed outage)", "Set to missing, then fill", outage.sum())
    out.loc[outage, "units_sold"] = np.nan

    # 10x entry errors: more than 4x the SKU's rolling 28-day median
    med = out.groupby("sku")["units_sold"].transform(lambda s: s.rolling(28, min_periods=7, center=True).median())
    spike = out["units_sold"] > 4 * med
    note("Spikes over 4x the 28-day median (case vs unit)", "Divide by 10", spike.sum())
    out.loc[spike, "units_sold"] = out.loc[spike, "units_sold"] / 10

    miss_u = out["units_sold"].isna().sum()
    out["units_sold"] = out.groupby("sku")["units_sold"].transform(lambda s: s.interpolate(limit_direction="both"))
    note("Missing units", "Interpolate within SKU", miss_u)

    miss_p = out["unit_price"].isna().sum()
    list_price = out[out["promo"] == 0].groupby("sku")["unit_price"].median()
    fill = out["sku"].map(list_price) * np.where(out["promo"] == 1, 0.9, 1.0)
    out["unit_price"] = out["unit_price"].fillna(fill)
    note("Missing price", "List price (90% on promo days)", miss_p)

    out["units_sold"] = out["units_sold"].round()
    out["revenue"] = out["units_sold"] * out["unit_price"]
    return out.reset_index(drop=True), pd.DataFrame(log)
