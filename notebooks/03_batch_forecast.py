# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Batch forecast with the fallback ladder
# MAGIC Writes the next 7 days of forecasts from the **champion**. If the champion can't be loaded or
# MAGIC produces bad output, falls back to the last published forecasts, then to the naive
# MAGIC 'same weekday last week' rule. The level used is stored with every row.

# COMMAND ----------
import sys, os
sys.path.append(os.path.abspath("../src"))
import mlflow
import pandas as pd
from shelfsense import registry
from shelfsense.lifecycle import fallback_forecast
from shelfsense.model import forecast_with

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "shelfsense_dev")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
model_name = f"{catalog}.{schema}.shelfsense_forecaster"
mlflow.set_registry_uri("databricks-uc")

sales = spark.table(f"{catalog}.{schema}.sales_daily").toPandas()
sales["date"] = pd.to_datetime(sales["date"])
dates = [sales["date"].max() + pd.Timedelta(days=d) for d in range(1, 8)]

# COMMAND ----------
champion_fc, version = None, registry.version_for(model_name, "champion")
try:
    info = mlflow.models.get_model_info(f"models:/{model_name}@champion")
    codes = mlflow.artifacts.load_dict(f"runs:/{info.run_id}/sku_codes.json")
    champion_fc = forecast_with(registry.load(model_name, "champion"), codes, {}, sales)
except Exception as e:
    print("Champion unavailable:", e)

try:
    last = spark.table(f"{catalog}.{schema}.forecasts").toPandas()
    last["date"] = pd.to_datetime(last["date"])
except Exception:
    last = None

fc, level = fallback_forecast(sales, champion_fc, last, dates)
fc = fc.assign(model_version=version if level == "champion" else None, source=level,
               created_at=pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None))
print("Forecast source:", level)
(spark.createDataFrame(fc[["date", "sku", "forecast_units", "model_version", "source", "created_at"]])
      .write.mode("append").option("mergeSchema", "true").saveAsTable(f"{catalog}.{schema}.forecasts"))
