# Changelog

## 1.2.1 (December 2026): learner edition
- Fix: `notebooks/00_eda_profiling` no longer calls `dbutils.data.summarize()`, which fails on
  Databricks Free Edition serverless compute; it uses `display()` instead.
- CD: `deploy.yml` is off until the repository variable `ENABLE_DATABRICKS_DEPLOY` is `true`,
  so a fresh copy does not show a failed Deploy run before credentials are set up.
- New: `docs/SETUP.md` (setup checklist) and `docs/LAB.md` (15 labs).
- New: issue templates for Epic, Feature and User story; `backlog.csv` with 1 epic, 5 features
  and 7 user stories, each with how it uses GitHub and Databricks; `scripts/create_backlog.py`
  to load the backlog with the GitHub CLI.

## 1.2.0
Monitoring, champion-challenger, lifecycle rules, test layers, benchmark (see README).
