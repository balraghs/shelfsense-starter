"""Integration test: train an artifact, start the API in-process, call its endpoints."""
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client():
    if not (ROOT / "artifacts" / "model.joblib").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "train_local.py")], check=True)
    sys.path.insert(0, str(ROOT))
    api = importlib.import_module("serve.api")
    return TestClient(api.app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["holdout_wape_pct"] < 20


def test_forecast_one_sku(client):
    r = client.post("/forecast", json={"sku": "SNK-001", "days": 7})
    assert r.status_code == 200
    rows = r.json()["forecast"]
    assert len(rows) == 7 and all(x["lower"] <= x["units"] <= x["upper"] for x in rows)


def test_unknown_sku_returns_404(client):
    assert client.post("/forecast", json={"sku": "NOPE-1"}).status_code == 404


def test_batch_returns_all_skus(client):
    assert client.post("/forecast/batch", json={}).json()["rows"] == 70
