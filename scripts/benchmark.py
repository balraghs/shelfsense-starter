"""Measure what ShelfSense needs from infrastructure, to size it from evidence rather than guesses.

    python scripts/benchmark.py            # writes artifacts/benchmark.json

Measures, for growing numbers of product-store series: feature build time, training time,
peak memory, model size, batch scoring throughput, and single-request latency (cold and warm).
Numbers depend on the machine; the trend is what matters.
"""
import io
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shelfsense.data import generate_sales, prepare  # noqa: E402
from shelfsense.features import FEATURES, TARGET, build_features  # noqa: E402
from shelfsense.model import _new_model  # noqa: E402

PARAMS = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31}


def make_series(n_series: int, days: int = 730) -> pd.DataFrame:
    """n_series product-store series, built from the 10-product catalogue with different seeds."""
    frames = []
    for k in range(int(np.ceil(n_series / 10))):
        d = generate_sales(days=days, end_date="2026-10-31", seed=100 + k)
        d["sku"] = d["sku"] + f"-S{k:04d}"
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    keep = sorted(df["sku"].unique())[:n_series]
    return prepare(df[df["sku"].isin(keep)])


def bench(n_series: int) -> dict:
    df = make_series(n_series)
    tracemalloc.start()
    t = time.perf_counter()
    f = build_features(df).dropna(subset=FEATURES + [TARGET])
    t_feat = time.perf_counter() - t
    t = time.perf_counter()
    model = _new_model(PARAMS).fit(f[FEATURES], f[TARGET])
    t_train = time.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    buf = io.BytesIO()
    joblib.dump(model, buf)
    X = f[FEATURES].tail(n_series * 7)
    t = time.perf_counter()
    for _ in range(5):
        model.predict(X)
    t_batch = (time.perf_counter() - t) / 5
    return {"series": n_series, "rows": len(df), "feature_s": round(t_feat, 2), "train_s": round(t_train, 2),
            "peak_mem_mb": round(peak / 1e6), "model_mb": round(buf.tell() / 1e6, 2),
            "batch_rows": len(X), "batch_ms": round(t_batch * 1000, 1), "rows_per_s": round(len(X) / t_batch)}


def warmup(n_series: int = 10) -> dict:
    """First prediction after loading is slower than the rest: the reason to warm a model up."""
    df = make_series(n_series)
    f = build_features(df).dropna(subset=FEATURES + [TARGET])
    model = _new_model(PARAMS).fit(f[FEATURES], f[TARGET])
    path = ROOT / "artifacts" / "bench_model.joblib"
    joblib.dump(model, path)
    x = f[FEATURES].tail(7)
    t = time.perf_counter()
    m = joblib.load(path)
    t_load = time.perf_counter() - t
    lat = []
    for _ in range(50):
        t = time.perf_counter()
        m.predict(x)
        lat.append((time.perf_counter() - t) * 1000)
    os.remove(path)
    return {"load_ms": round(t_load * 1000, 1), "first_predict_ms": round(lat[0], 2),
            "warm_p50_ms": round(float(np.median(lat[1:])), 2)}


if __name__ == "__main__":
    sizes = [int(s) for s in sys.argv[1:]] or [10, 50, 200, 500]
    (ROOT / "artifacts").mkdir(exist_ok=True)
    out = {"machine": {"cpus": os.cpu_count()}, "results": [], "warmup": warmup()}
    for n in sizes:
        r = bench(n)
        print(r, flush=True)
        out["results"].append(r)
    print(out["warmup"])
    json.dump(out, open(ROOT / "artifacts" / "benchmark.json", "w"), indent=1)
