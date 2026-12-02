"""Train the forecaster and save a deployable artifact for the serving API.

    python scripts/train_local.py            # synthetic data
    python scripts/train_local.py my.csv     # your own validated sales file

Writes artifacts/model.joblib (model + metadata) and artifacts/recent_sales.csv
(the last 60 days of sales, which the API needs to build lag features).
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shelfsense import __version__  # noqa: E402
from shelfsense.data import generate_sales, prepare, validate_sales  # noqa: E402
from shelfsense.model import error_spread, train_and_evaluate  # noqa: E402


def main(path: str | None = None) -> None:
    raw = pd.read_csv(path) if path else generate_sales(days=730, end_date="2026-10-31")
    problems = validate_sales(raw)
    if problems:
        raise SystemExit("Data validation failed: " + "; ".join(problems))
    sales = prepare(raw)
    result = train_and_evaluate(sales)
    if not result.passes_gate:
        raise SystemExit(f"Model failed the release gate: {result.metrics}")
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    joblib.dump({
        "model": result.model, "sku_codes": result.sku_codes, "err_std": error_spread(result),
        "metrics": result.metrics, "baseline_metrics": result.baseline_metrics, "params": result.params,
        "app_version": __version__, "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_end": sales["date"].max().date().isoformat(),
    }, out / "model.joblib")
    sales[sales["date"] > sales["date"].max() - pd.Timedelta(days=60)].to_csv(out / "recent_sales.csv", index=False)
    print(f"Saved artifacts/model.joblib  WAPE {result.metrics['WAPE %']:.1f}%  sklearn {sklearn.__version__}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
