# ShelfSense: 7-day sales forecasting for a CPG business

> **Learning MLOps with this repository?** Start with [docs/SETUP.md](docs/SETUP.md) (30 minutes),
> then work through [docs/LAB.md](docs/LAB.md) (15 labs, about 3.5 hours) with the
> *ShelfSense GitHub Databricks Guide*. The backlog for the labs is in [backlog.csv](backlog.csv),
> and **Issues > New issue** offers Epic, Feature and User story templates.

Case-study app for the *DevOps & MLOps for Product Leaders* session (E&ICT Academy, IIT Kanpur).
It shows the full lifecycle of a data-driven product: application development, data engineering,
CI/CD, ML engineering and a business decision at the end.

| Feature | Where in the app |
|---|---|
| Sales dashboard: historical sales and KPIs | **Sales dashboard** |
| Upload or generate synthetic sales data (validated on upload) | **Data management** |
| Sales by product and category, weekday pattern, promo lift | **Sales analytics** |
| Predict sales for the next 7 days, with a promotion what-if | **Forecast** |
| Accuracy (WAPE, MAPE, RMSE, bias) vs a naive baseline, feature importance | **Model insights** |
| Actual vs predicted on a 28-day holdout | **Actual vs predicted** |

## Tool stack

| Need | Tool |
|---|---|
| AI coding assistant | Claude Code or GitHub Copilot for the repo; Databricks Assistant inside notebooks |
| Application | Python + Streamlit |
| Source control | Git + GitHub |
| CI/CD | GitHub Actions (`.github/workflows/ci.yml`, `deploy.yml`) |
| Automated testing | Pytest (unit, data-quality and model-quality tests) |
| ML development | Databricks Free Edition notebooks (`notebooks/`) on serverless compute |
| ML framework | scikit-learn `HistGradientBoostingRegressor` |
| Experiment tracking and registry | MLflow on Databricks, models registered in Unity Catalog |
| Deployment | Databricks Asset Bundle (`databricks.yml`) → Databricks Job + Databricks App |

## New in 1.2.0 (Part 3: monitoring, lifecycle, testing, infrastructure)

| Addition | Files |
|---|---|
| Drift (PSI), accuracy reports, 17-week degradation simulation and retraining-policy backtest | `src/shelfsense/monitoring.py` |
| Champion–challenger rules, retirement rules, fallback ladder | `src/shelfsense/lifecycle.py` |
| MLflow 3 helpers: register, set alias, load, roll back | `src/shelfsense/registry.py` |
| Monitoring tables + dashboard queries + SQL alerts | `notebooks/05_monitoring.py` (replaces 04) |
| Champion–challenger with a human approval widget | `notebooks/06_champion_challenger.py` |
| Batch forecast with the fallback ladder; `run_if: ALL_DONE` | `notebooks/03_batch_forecast.py`, `databricks.yml` |
| Notebook 02 now registers a **challenger**; promotion happens only in 06 | `notebooks/02_train_register.py` |
| Tests split into `tests/unit` (33), `tests/integration` (5), `tests/e2e` (1) | `tests/` |
| Test job that runs pytest on Databricks | `notebooks/07_run_tests.py`, job `shelfsense-tests` in `databricks.yml` |
| Infrastructure benchmark: time, memory, throughput, warm-up | `scripts/benchmark.py` |

Weekly job order: `01 ingest → 02 train (challenger) → 06 champion–challenger → 03 forecast → 05 monitoring`.
To promote on Databricks, rerun notebook 06 with the `approved_by` widget set.

MLflow note: MLflow 3.x saves scikit-learn models with skops; `registry.py` passes the required
`skops_trusted_types`. This was found by `tests/integration/test_mlflow_registry.py`.

```bash
pytest tests/unit          # ~2 s
pytest tests/integration   # ~11 s (temporary local MLflow store)
pytest tests/e2e           # ~8 s, the whole weekly loop
python scripts/benchmark.py 10 50 200 500
```

## New in 1.1.0 (for the MLOps session)

| Addition | Files | Used in |
|---|---|---|
| EDA and profiling on a deliberately dirty copy of the data | `src/shelfsense/profiling.py`, `notebooks/00_eda_profiling.py` | Sprint Zero |
| Online forecasting API | `serve/api.py`, `scripts/train_local.py` | Serving patterns |
| Container image with pinned libraries, non-root user, health check | `Dockerfile`, `requirements-serve.txt`, `.dockerignore` | Containers |
| Kubernetes manifests: Deployment, Service, autoscaler, ConfigMap, Secret | `k8s/shelfsense-api.yaml` (illustrative) | Containers |
| CI job that trains, builds the image and smoke-tests it | `.github/workflows/ci.yml` (`container` job) | CI/CD/CT |
| 7 more tests: profiling and API integration | `tests/test_profiling.py`, `tests/test_api.py` | CI/CD/CT |

Fix in 1.1.0: lint now ignores the Databricks globals (`spark`, `dbutils`) in `notebooks/`. In 1.0.0 the CI lint step would have failed on them.

### Run the forecasting API

```bash
python scripts/train_local.py          # writes artifacts/model.joblib and recent_sales.csv
uvicorn serve.api:app --port 8000      # then open http://localhost:8000/docs
```

With Docker installed:

```bash
python scripts/train_local.py
docker build -t shelfsense-api:1.1.0 .
docker run -p 8000:8000 -e SHELFSENSE_API_KEY=change-me shelfsense-api:1.1.0
```

Train with the same library versions the image uses (`pip install -r requirements-serve.txt`), so the saved model loads cleanly inside the container.

## Run locally (5 minutes)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -v              # 39 tests: unit, integration and end-to-end
streamlit run app.py   # opens http://localhost:8501
```

## Repository layout

```
app.py                     Streamlit UI (six pages)
src/shelfsense/data.py     synthetic generator, validation (data quality gate), KPIs
src/shelfsense/features.py lag / rolling / calendar features (all ≥7 days old: no leakage)
src/shelfsense/model.py    train, holdout evaluation, release gate, 7-day forecast
src/shelfsense/metrics.py  WAPE, MAPE, RMSE, bias
tests/                     pytest suite run by CI
serve/api.py               FastAPI forecasting service
scripts/train_local.py     train and save a deployable model artifact
Dockerfile, k8s/           container image and Kubernetes manifests
notebooks/00               EDA and profiling (Sprint Zero)
notebooks/01..07           Databricks pipeline, monitoring, champion–challenger and test job
databricks.yml             bundle: weekly training job + app, dev and prod targets
app.yaml                   Databricks Apps entry point
.github/workflows/         CI (lint, test, package) and CD (dev auto, prod with approval)
```

## The model in one paragraph

One global gradient-boosting model covers all SKUs. Every feature is at least 7 days old
(sales 7/14/21/28 days ago, rolling means, weekday, month, festive season, promotion, price), so
the model forecasts each of the next 7 days directly from known history. It is scored on the last
28 days, which it never saw, against a naive baseline ("same weekday last week").
**Release gate:** the model ships only if it beats the baseline and its WAPE is under 20%.

## Set up on Databricks Free Edition

1. Sign up at databricks.com/learn/free-edition.
2. In the workspace: **Settings → Developer → Access tokens** → generate a token.
3. In GitHub: **Settings → Secrets and variables → Actions** → add `DATABRICKS_HOST`
   (your workspace URL) and `DATABRICKS_TOKEN`. Under **Variables**, add `ENABLE_DATABRICKS_DEPLOY` = `true`
   (the Deploy workflow is off until you do; new in 1.2.1).
4. In GitHub: **Settings → Environments** → create `dev` and `production`; add yourself as a
   required reviewer on `production`. This is the human approval step before prod.
5. Push to `main`. CI runs tests; on success, Deploy publishes the bundle to dev, then waits for approval for prod.
6. In Databricks, run the job `shelfsense-training-dev` once to create tables, MLflow runs and the registered model.

Or from your laptop: `databricks bundle deploy -t dev && databricks bundle run shelfsense_app -t dev`.

### Free Edition limits that matter here

- Serverless compute only, with a daily quota; no GPUs (not needed for this model).
- Up to 3 Databricks Apps per account; an app stops 24 hours after it starts or redeploys. Restart it before a demo.
- One workspace, so `dev` and `prod` are separate folders and names in the same workspace.
- Max 5 concurrent job tasks; limited model-serving endpoints. This project uses batch forecasting, so it does not need a serving endpoint.

Source: https://docs.databricks.com/aws/en/getting-started/free-edition-limitations

## Classroom exercises

1. **Break the build.** Change `MAX_WAPE` in `model.py` to `5.0`, open a pull request, and watch CI block the merge.
2. **Bad data.** Upload a CSV with a negative `units_sold` value on the Data management page. The upload is rejected.
3. **Drift.** Generate data with a different seed or fewer days and compare Model insights before and after.
4. **Business decision.** On Forecast, put two Snacks SKUs on promotion and read the change in units and revenue.

On Databricks the app trains in-session on the data it has (synthetic or uploaded). The production
path is the job: `03_batch_forecast` writes `forecasts` to Unity Catalog using the `champion` model.
