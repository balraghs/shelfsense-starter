# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Monitoring: drift, accuracy and pipeline health
# MAGIC Writes three monitoring tables that an AI/BI dashboard and SQL alerts read:
# MAGIC * `monitor_drift` · PSI per feature and category, this week vs the training window
# MAGIC * `monitor_accuracy` · WAPE and bias on forecasts whose actual sales have arrived
# MAGIC * `monitor_runs` · one row per run: rows, freshness, champion version, forecast source
# MAGIC
# MAGIC Then sets the task value `needs_retrain` for the CT trigger.

# COMMAND ----------
import sys, os
sys.path.append(os.path.abspath("../src"))
import pandas as pd
from shelfsense import registry
from shelfsense.features import build_features
from shelfsense.monitoring import PSI_ALERT, WAPE_ALERT, accuracy_report, feature_drift

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "shelfsense_dev")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")


def T(name):
    return f"{catalog}.{schema}.{name}"


now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)

sales = spark.table(T("sales_daily")).toPandas()
sales["date"] = pd.to_datetime(sales["date"])
f = build_features(sales)
end = f["date"].max()
current = f[f["date"] > end - pd.Timedelta(days=7)]
reference = f[(f["date"] <= end - pd.Timedelta(days=35)) & (f["date"] > end - pd.Timedelta(days=125))]

# COMMAND ----------
drift = feature_drift(reference, current).assign(checked_at=now)
spark.createDataFrame(drift).write.mode("append").option("mergeSchema", "true").saveAsTable(T("monitor_drift"))
display(drift)

# COMMAND ----------
try:
    fc = spark.table(T("forecasts")).toPandas()
    fc["date"] = pd.to_datetime(fc["date"])
    fc = fc.sort_values("created_at").drop_duplicates(["date", "sku"], keep="last")
    scored = fc.merge(sales[["date", "sku", "category", "units_sold"]], on=["date", "sku"]) \
               .rename(columns={"units_sold": "actual", "forecast_units": "forecast"})
    acc = accuracy_report(scored).assign(checked_at=now)
    spark.createDataFrame(acc).write.mode("append").option("mergeSchema", "true").saveAsTable(T("monitor_accuracy"))
    display(acc)
except Exception as e:
    acc = None
    print("No matured forecasts yet:", e)

# COMMAND ----------
run = pd.DataFrame([{"checked_at": now, "rows_in": len(sales), "latest_sales_date": end,
                     "hours_since_latest_data": (now - end).total_seconds() / 3600,
                     "champion_version": registry.version_for(f"{catalog}.{schema}.shelfsense_forecaster", "champion")}])
spark.createDataFrame(run).write.mode("append").option("mergeSchema", "true").saveAsTable(T("monitor_runs"))

needs = bool((drift.query("segment == 'All' and feature == 'lag_7'")["psi"] > 0.3).any()
             or (acc is not None and (acc["wape"] > WAPE_ALERT).any()))
dbutils.jobs.taskValues.set(key="needs_retrain", value=needs)
print("needs_retrain:", needs, "| PSI alert level:", PSI_ALERT, "| WAPE alert level:", WAPE_ALERT)

# COMMAND ----------
# MAGIC %md
# MAGIC ### Dashboard and alerts (Databricks SQL, on the free 2X-Small warehouse)
# MAGIC **Dashboard dataset, accuracy trend**
# MAGIC ```sql
# MAGIC SELECT date_trunc('week', checked_at) AS week, segment, avg(wape) AS wape, avg(bias) AS bias
# MAGIC FROM workspace.shelfsense_dev.monitor_accuracy GROUP BY ALL ORDER BY week
# MAGIC ```
# MAGIC **SQL alert, accuracy** (trigger when value > 20, notify the model owner)
# MAGIC ```sql
# MAGIC SELECT max(wape) AS value FROM workspace.shelfsense_dev.monitor_accuracy
# MAGIC WHERE checked_at > current_timestamp() - INTERVAL 8 DAYS
# MAGIC ```
# MAGIC **SQL alert, freshness** (trigger when value > 30 hours)
# MAGIC ```sql
# MAGIC SELECT min(hours_since_latest_data) AS value FROM workspace.shelfsense_dev.monitor_runs
# MAGIC WHERE checked_at > current_timestamp() - INTERVAL 1 DAY
# MAGIC ```
