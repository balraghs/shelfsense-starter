# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Train, evaluate, track and register a challenger
# MAGIC Trains candidate models, logs every run to MLflow, and registers the best one in Unity Catalog
# MAGIC with the alias **challenger**. Promotion to **champion** happens in notebook 06, never here.

# COMMAND ----------
import sys, os
sys.path.append(os.path.abspath("../src"))
import mlflow
from shelfsense import registry
from shelfsense.model import MAX_WAPE, train_and_evaluate

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "shelfsense_dev")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
model_name = f"{catalog}.{schema}.shelfsense_forecaster"

mlflow.set_registry_uri("databricks-uc")
user = spark.sql("SELECT current_user()").collect()[0][0]
mlflow.set_experiment(f"/Users/{user}/shelfsense-forecasting")

try:
    table_version = dbutils.jobs.taskValues.get(taskKey="ingest_validate", key="sales_table_version")
except Exception:
    table_version = None  # running interactively
sales = spark.table(f"{catalog}.{schema}.sales_daily").toPandas()

# COMMAND ----------
candidates = [
    {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 15},
    {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31},
    {"max_iter": 400, "learning_rate": 0.03, "max_leaf_nodes": 63},
]
results = [train_and_evaluate(sales, params=p) for p in candidates]
best = min(results, key=lambda r: r.metrics["WAPE %"])
print(f"Best WAPE {best.metrics['WAPE %']:.2f}% vs baseline {best.baseline_metrics['WAPE %']:.2f}%")

# COMMAND ----------
# Release gate: never register a model that fails it.
if not best.passes_gate:
    raise ValueError(f"Model failed the gate (must beat baseline and WAPE < {MAX_WAPE}%). Not registering.")

run_id, version = registry.log_and_register(best, sales, model_name, data_version=table_version)
registry.set_alias(model_name, "challenger", version)
if registry.version_for(model_name, "champion") is None:
    registry.set_alias(model_name, "champion", version)   # very first model: nothing to compare against
dbutils.jobs.taskValues.set(key="challenger_version", value=version)
print(f"Registered {model_name} v{version} as challenger (run {run_id})")
