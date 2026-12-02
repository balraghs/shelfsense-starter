# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Champion–challenger decision
# MAGIC Scores the **champion** and the **challenger** on the same recent holdout, applies the automated
# MAGIC promotion checks, logs the comparison, and moves the champion alias **only** when the checks pass
# MAGIC *and* a person has approved (widget `approved_by`). Otherwise the champion keeps serving.

# COMMAND ----------
import sys, os
sys.path.append(os.path.abspath("../src"))
import mlflow
import pandas as pd
from shelfsense import registry
from shelfsense.features import FEATURES, build_features
from shelfsense.lifecycle import champion_challenger

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "shelfsense_dev")
dbutils.widgets.text("approved_by", "")          # e.g. the category head's email; empty = not approved
dbutils.widgets.dropdown("change_freeze", "false", ["false", "true"])
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
model_name = f"{catalog}.{schema}.shelfsense_forecaster"
mlflow.set_registry_uri("databricks-uc")

champ_v, chall_v = registry.version_for(model_name, "champion"), registry.version_for(model_name, "challenger")
print("champion:", champ_v, "challenger:", chall_v)

# COMMAND ----------
sales = spark.table(f"{catalog}.{schema}.sales_daily").toPandas()
sales["date"] = pd.to_datetime(sales["date"])
cut = sales["date"].max() - pd.Timedelta(days=28)

def predictions(alias):
    uri = f"models:/{model_name}@{alias}"
    info = mlflow.models.get_model_info(uri)
    codes = mlflow.artifacts.load_dict(f"runs:/{info.run_id}/sku_codes.json")
    f = build_features(sales, codes).dropna(subset=FEATURES)
    f = f[f["date"] > cut]
    return f, registry.load(model_name, alias).predict(f[FEATURES]).clip(0)

f, champ_pred = predictions("champion")
_, chall_pred = predictions("challenger")
holdout = f[["date", "sku", "category"]].assign(actual=f["units_sold"].values, champion=champ_pred, challenger=chall_pred)

decision = champion_challenger(holdout, freeze=dbutils.widgets.get("change_freeze") == "true")
display(decision.table)
print("\n".join(decision.reasons))

# COMMAND ----------
approved_by = dbutils.widgets.get("approved_by").strip()
with mlflow.start_run(run_name=f"champion-challenger v{champ_v} vs v{chall_v}"):
    mlflow.log_table(decision.table, "comparison.json")
    mlflow.log_dict({"promote_checks_passed": decision.promote, "reasons": decision.reasons, "approved_by": approved_by}, "decision.json")

if champ_v == chall_v:
    print("Challenger is already champion.")
elif decision.promote and approved_by:
    registry.set_alias(model_name, "champion", chall_v)
    print(f"Promoted v{chall_v} to champion, approved by {approved_by}. Rollback: move the alias back to v{champ_v}.")
elif decision.promote:
    print("Checks passed. Waiting for a person: rerun with approved_by set. Champion unchanged.")
else:
    print(f"Not promoted. Champion stays v{champ_v}.")
