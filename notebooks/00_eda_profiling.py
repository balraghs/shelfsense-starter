# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Exploratory data analysis and profiling
# MAGIC Sprint Zero notebook. It makes a "dirty" copy of the sales data with the problems real feeds have,
# MAGIC profiles it, cleans it with documented rules, and checks the result.
# MAGIC
# MAGIC Tip: `display(df)` gives a sortable, filterable table; click **+ > Visualization** to chart it.
# MAGIC The **Data Profile** tab and `dbutils.data.summarize(df)` need classic compute; Free Edition is serverless only.

# COMMAND ----------
import sys, os
sys.path.append(os.path.abspath("../src"))
import pandas as pd
from shelfsense.data import generate_sales, prepare, validate_sales
from shelfsense.profiling import clean, make_dirty, overview, profile

raw = make_dirty(prepare(generate_sales(days=730, end_date="2026-10-31")))
overview(raw)

# COMMAND ----------
# MAGIC %md ## 1. Column profile: types, missing values, distinct values, summary statistics

# COMMAND ----------
display(profile(raw).round(2))

# COMMAND ----------
# MAGIC %md ## 2. Explore the full table (sort, filter, add a visualization)

# COMMAND ----------
sdf = spark.createDataFrame(raw)
display(sdf)  # then + > Visualization. dbutils.data.summarize() is not supported on serverless

# COMMAND ----------
# MAGIC %md ## 3. Quality checks the pipeline will enforce

# COMMAND ----------
validate_sales(raw)

# COMMAND ----------
# MAGIC %md ## 4. Patterns worth turning into features

# COMMAND ----------
d = raw.dropna(subset=["units_sold"]).copy()
d["date"] = pd.to_datetime(d["date"])
d["weekday"] = d["date"].dt.day_name()
display(d.groupby("weekday")["units_sold"].median().reset_index())
display(d.groupby(["promo"])["units_sold"].median().reset_index())

# COMMAND ----------
# MAGIC %md ## 5. Clean with documented rules, then re-validate

# COMMAND ----------
cleaned, log = clean(raw)
display(log)
print("Problems after cleaning:", validate_sales(cleaned) or "none")
display(profile(cleaned).round(2))
