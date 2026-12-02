"""ShelfSense online forecasting API (FastAPI).

Run locally:   uvicorn serve.api:app --port 8000      (after python scripts/train_local.py)
Run in Docker: docker build -t shelfsense-api . && docker run -p 8000:8000 shelfsense-api
Docs:          http://localhost:8000/docs
"""
import os
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shelfsense.data import prepare  # noqa: E402
from shelfsense.model import forecast_with  # noqa: E402

# Configuration comes from the environment, never from code (12-factor style).
MODEL_PATH = os.getenv("MODEL_PATH", str(ROOT / "artifacts" / "model.joblib"))
HISTORY_PATH = os.getenv("HISTORY_PATH", str(ROOT / "artifacts" / "recent_sales.csv"))
API_KEY = os.getenv("SHELFSENSE_API_KEY")  # a secret: injected at runtime, optional locally

bundle = joblib.load(MODEL_PATH)
history = prepare(pd.read_csv(HISTORY_PATH))  # stand-in for an online feature store
app = FastAPI(title="ShelfSense forecasting API", version=bundle["app_version"])


class ForecastRequest(BaseModel):
    sku: str = Field(examples=["SNK-001"])
    days: int = Field(7, ge=1, le=7)
    promo: bool = False
    api_key: str | None = None


class BatchRequest(BaseModel):
    skus: list[str] | None = None  # None = every SKU
    promo_skus: list[str] = []
    api_key: str | None = None


def _check_key(key: str | None) -> None:
    if API_KEY and key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/health")
def health():
    return {"status": "ok", "app_version": bundle["app_version"], "trained_at": bundle["trained_at"],
            "data_end": bundle["data_end"], "holdout_wape_pct": round(bundle["metrics"]["WAPE %"], 2)}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    _check_key(req.api_key)
    if req.sku not in bundle["sku_codes"]:
        raise HTTPException(status_code=404, detail=f"Unknown SKU {req.sku}")
    t = time.perf_counter()
    hist = history[history["sku"] == req.sku]
    fc = forecast_with(bundle["model"], bundle["sku_codes"], bundle["err_std"], hist, req.days,
                       {req.sku: int(req.promo)})
    return {"sku": req.sku, "latency_ms": round((time.perf_counter() - t) * 1000, 1),
            "forecast": [{"date": d.date().isoformat(), "units": int(u), "lower": int(lo), "upper": int(hi)}
                         for d, u, lo, hi in zip(fc["date"], fc["forecast_units"], fc["lower"], fc["upper"])]}


@app.post("/forecast/batch")
def forecast_batch(req: BatchRequest):
    _check_key(req.api_key)
    hist = history if req.skus is None else history[history["sku"].isin(req.skus)]
    fc = forecast_with(bundle["model"], bundle["sku_codes"], bundle["err_std"], hist, 7,
                       {s: 1 for s in req.promo_skus})
    fc["date"] = fc["date"].dt.date.astype(str)
    return {"rows": len(fc), "forecast": fc[["date", "sku", "forecast_units", "lower", "upper"]].to_dict("records")}
