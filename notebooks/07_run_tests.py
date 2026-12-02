# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Run the test suite on Databricks
# MAGIC Runs the same pytest suite CI runs, but on Databricks serverless compute, so you can check the
# MAGIC code against the platform's library versions. Integration tests use a temporary local MLflow store,
# MAGIC so they never touch the real registry.

# COMMAND ----------
# MAGIC %pip install pytest --quiet

# COMMAND ----------
import os, sys, pytest
repo = os.path.abspath("..")
sys.path.append(os.path.join(repo, "src"))
sys.dont_write_bytecode = True   # workspace files are read-only for .pyc caches
dbutils.widgets.text("layer", "unit integration")   # the job passes "unit integration" or "e2e"
layers = dbutils.widgets.get("layer").split()
code = pytest.main(["-q", "-p", "no:cacheprovider", *[os.path.join(repo, "tests", name) for name in layers]])
if code != 0:
    raise SystemExit(f"Tests failed (exit code {code})")
