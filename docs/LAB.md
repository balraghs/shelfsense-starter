# ShelfSense MLOps lab sheet

Fifteen labs take ShelfSense from code to a monitored model on GitHub and Databricks Free Edition.
Allow about 3.5 hours, or split it over two sessions (labs 1 to 7, then 8 to 15).
Finish **docs/SETUP.md** first. Each lab says what to do, what you should see, and one question to answer.
The section numbers point to the *ShelfSense GitHub Databricks Guide*, which has screenshots of every screen.

Throughout, `<you>` is your GitHub user name and `T` means `workspace.shelfsense_dev`.

---

## Part A · GitHub: code, CI and the plan

### Lab 1 · Your repository and CI (10 min, guide 3 to 5)
1. Open your `shelfsense-lab` repository. Read `README.md` and `.github/workflows/ci.yml`.
2. Open **Actions > CI** and the latest run. Expand **Lint** and **Unit tests**.

**You should see:** 3 jobs (test, package, container), all green; about 33 unit tests pass.
**Question:** which step would stop a pull request if someone broke the forecast model?

### Lab 2 · Break the build (15 min, guide 5.1 to 5.3)
1. Open `src/shelfsense/model.py`, click the pencil, change `MAX_WAPE = 20.0` to `MAX_WAPE = 5.0`.
2. Choose **Create a new branch for this commit and start a pull request**, branch `lab/break-the-build`, then **Propose changes** and **Create pull request**.
3. Wait for CI. Open the failed check and find the failing test.
4. Close the pull request without merging and delete the branch.

**You should see:** `test_model.py` fails because the model's WAPE (about 6 to 8%) is not below 5%. The **Merge** button warns that checks failed.
**Question:** what should happen if a product leader asks for a "quick fix" that lowers the gate?
**Extra:** in **Settings > Rules > Rulesets**, require a pull request and the CI status checks on `main`, so failed checks block merging for everyone. (Enforced on public repositories; private ones need GitHub Pro or Team.)

### Lab 3 · Plan the work: epics, features, user stories (25 min, guide 6)
1. Open `backlog.csv`. It holds 1 epic, 5 features and 7 user stories, with how each uses GitHub and Databricks.
2. **Issues > Labels:** check `epic`, `feature` and `user-story` exist; create them if not (colours are in the CSV loader script).
3. **Issues > Milestones > New milestone:** `v1.2.1 - MVP forecast release`, due two weeks from today.
4. **Issues > New issue:** use the **Epic** template for E1, the **Feature** template for F1 to F5, the **User story** template for S1 to S7. Copy text from the CSV. Set the milestone on each.
5. Open the epic. **Create sub-issue > Add existing issue** (Alt+Shift+A): add F1 to F5. On each feature add its stories.

Short of time? Run `python scripts/create_backlog.py --repo <you>/shelfsense-lab` (needs the GitHub CLI, signed in as you).

**You should see:** the epic shows "Sub-issues 0 of 5"; each feature shows its stories.
**Question:** which story would you cut if the release date moved forward a week, and why?

### Lab 4 · Track progress: project, sprint, burndown (20 min, guide 7 and 8)
1. **Projects > New project > Team planning**. Name it `ShelfSense Delivery`, import open issues from `shelfsense-lab`.
2. In **Backlog**, filter `label:user-story`. Set **Estimate** from the CSV and **Iteration**: S1 to S4 current, S5 to S7 next.
3. Open **Board**. Move S1 to **In progress**.
4. **Insights > New chart**: Layout **Stacked area**, X-axis **Time**, Y-axis **Sum of Estimate**, filter `iteration:@current`. Name it "Sprint burndown". Save.

**You should see:** a board with WIP counts; a burn-up chart and your sprint chart (they fill in day by day).
**Question:** what would a flat line on the burndown for three days tell you?

---

## Part B · Databricks Free Edition: data to monitored model

Open your Git folder `shelfsense-lab` in Databricks. Run every notebook on **Serverless**. Run them **in this order**.

### Lab 5 · EDA (15 min, guide 11)
1. Run `notebooks/00_eda_profiling` (**Run all**).
2. Read the overview and the column profile. Under the `display(d.groupby("weekday")...)` output click **+ > Visualization > Bar**.

**You should see:** 7,345 rows with 45 duplicates, missing values and a negative `units_sold`; weekends sell more than weekdays.
**Question:** which three problems in the raw data must the pipeline reject?

### Lab 6 · ETL and Unity Catalog (20 min, guide 12)
1. Run `notebooks/01_ingest_validate`.
2. Open **Catalog > workspace > shelfsense_dev > sales_daily**: **Sample Data** (attach the Serverless Starter Warehouse if asked), **Details**, **History**, **Lineage**.
3. Bad data: in notebook 01, add a cell after `raw = generate_sales(days=730)` with `raw.loc[0, "units_sold"] = -5`, and run all.
4. Delete that cell and run all again.

**You should see:** "Wrote 7,300 rows to workspace.shelfsense_dev.sales_daily". Step 3 stops with `Data validation failed: Negative units_sold values found.` and the table is not overwritten. History shows one version per successful run.
**Question:** why is it better for the pipeline to stop than to drop the bad row silently?

### Lab 7 · Feature pipeline and feature table (15 min, guide 13.1)
1. Read `src/shelfsense/features.py`. Note: every lag is at least 7 days old.
2. Stretch, publish a feature table: create a new notebook in `notebooks/` and run:
```python
import sys, os, pandas as pd
sys.path.append(os.path.abspath("../src"))
from shelfsense.features import FEATURES, build_features
T = "workspace.shelfsense_dev"
s = spark.table(f"{T}.sales_daily").toPandas()
s["date"] = pd.to_datetime(s["date"])
f = build_features(s).dropna(subset=FEATURES)[["sku", "date", *FEATURES]]
spark.createDataFrame(f).write.mode("overwrite").saveAsTable(f"{T}.sku_daily_features")
spark.sql(f"ALTER TABLE {T}.sku_daily_features ALTER COLUMN sku SET NOT NULL")
spark.sql(f"ALTER TABLE {T}.sku_daily_features ALTER COLUMN date SET NOT NULL")
spark.sql(f"ALTER TABLE {T}.sku_daily_features ADD CONSTRAINT sku_daily_features_pk PRIMARY KEY (sku, date TIMESERIES)")
```
3. Open the table in Catalog.

**You should see:** a table with a primary key on (sku, date); Unity Catalog treats a Delta table with a primary key as a feature table.
**Question:** what goes wrong if training and scoring compute features with different code?

### Lab 8 · Train and register (15 min, guide 14 and 15)
1. Run `notebooks/02_train_register`.
2. Open **Experiments > shelfsense-forecasting**: compare the 3 runs (chart view).
3. Open **Catalog > T > Models > shelfsense_forecaster**.

**You should see:** "Best WAPE x% vs baseline y%" with the model well ahead of the baseline; version 1 with aliases **@challenger** and **@champion** (the very first model becomes champion).
**Question:** which parameter on the model version links it to the exact data it was trained on?

### Lab 9 · Champion and challenger: rollout and rollback (20 min, guide 16)
1. Run `02_train_register` again (version 2 becomes @challenger).
2. Run `notebooks/06_champion_challenger` with `approved_by` empty.
3. Set `approved_by` to your name in the **Parameters** panel. The decision cell re-runs.
4. Rollback drill: on the model page, open version 1, **Edit aliases**, add `champion` (this moves it from version 2), or run
   `MlflowClient().set_registered_model_alias("workspace.shelfsense_dev.shelfsense_forecaster", "champion", 1)`.

**You should see:** on the same data, version 2 equals version 1, so the checks report "Overall WAPE not better by 0.2 pts" and the champion stays. That is the right decision. On new data (lab 12) the challenger can win, and then promotion needs `approved_by`.
**Question:** who in your organisation should be the `approved_by` for this model, and why not the data scientist?

### Lab 10 · Batch forecast (10 min, guide 17.2)
1. Run `notebooks/03_batch_forecast`. Open `T.forecasts` in Catalog.

**You should see:** 70 rows per run: 7 days for each of 10 SKUs, scored by the champion.
**Question:** why is a weekly batch forecast enough for ShelfSense, without a real-time endpoint?

### Lab 11 · Monitoring and drift (20 min, guide 13.2)
1. Run `notebooks/05_monitoring`. Read `monitor_drift` and the `needs_retrain` line.
2. Simulate a demand shift: in a new cell or the SQL editor run
```python
mx = spark.sql("SELECT max(date) FROM workspace.shelfsense_dev.sales_daily").first()[0]
spark.sql(f"""UPDATE workspace.shelfsense_dev.sales_daily
              SET units_sold = units_sold * 1.6, revenue = revenue * 1.6
              WHERE date > timestamp'{mx}' - INTERVAL 14 DAYS""")
```
3. Run `05_monitoring` again.

**You should see:** first run, `needs_retrain: False`. After the shift, `lag_7` PSI for **All** jumps above 0.3 (about 2.5 in testing) and `needs_retrain: True`.
**Question:** rolling means show "alert" even before the shift. Why might that be seasonal, not a problem?

### Lab 12 · Retraining (15 min, guides 14 to 16)
1. With the shifted data still in place, run `02_train_register` (new challenger), then `06_champion_challenger` with `approved_by` set.
2. Undo the shift with Delta time travel: in **Catalog > sales_daily > History** find the version before the UPDATE, then run
   `RESTORE TABLE workspace.shelfsense_dev.sales_daily TO VERSION AS OF <n>`.

**You should see:** a new model version trained on the shifted data; notebook 06 decides on the evidence; the table returns to its earlier version.
**Question:** what should trigger retraining in production: a schedule, drift, accuracy, or a person?

---

## Part C · Deploy, cost and release

### Lab 13 · Continuous delivery: job and app (25 min, guide 17)
Choose one route.
- **A. From GitHub (full CD):**
  1. Databricks: **Settings > Developer > Access tokens > Generate new token** (90 days). Copy it once.
  2. GitHub repo: **Settings > Secrets and variables > Actions**: secrets `DATABRICKS_HOST` (your workspace URL, `https://...cloud.databricks.com`) and `DATABRICKS_TOKEN`; under **Variables** add `ENABLE_DATABRICKS_DEPLOY` = `true`.
  3. **Settings > Environments**: create `dev` and `production`; on `production` add yourself as a required reviewer.
  4. Push any commit to `main`. Watch **Actions > Deploy**: dev deploys, prod waits for your approval.
- **B. From the workspace (no token):** open your Git folder, click **Open in bundle editor**, choose target **dev** and deploy.

Then open **Jobs & Pipelines > [dev ...] shelfsense-training-dev**, click **Run now**, and open the run graph. Open the app switcher > **Databricks Apps > shelfsense-dev > Start**, then open its URL.

**You should see:** a 5-task job (ingest, train, champion-challenger, forecast, monitoring) that succeeds; the ShelfSense app with its six pages.
**Question:** what does the `production` approval protect against?

### Lab 14 · Cost (10 min, guide 18)
1. **SQL Editor > + > Query**, run:
```sql
SELECT usage_date, billing_origin_product, usage_metadata.job_id,
       ROUND(SUM(usage_quantity), 3) AS dbus
FROM system.billing.usage
WHERE usage_date >= current_date() - INTERVAL 30 DAYS
GROUP BY ALL ORDER BY usage_date DESC, dbus DESC
```
2. **+ Add visualization > Bar**: X `usage_date`, Y `dbus`, group by `billing_origin_product`.

**You should see:** DBUs by product. Billing data can lag by up to a day, so today's runs may not show yet.
**Question:** which costs more each week in your workspace: training, the app, or SQL?

### Lab 15 · Release (10 min, guide 5.4)
1. Close the stories you finished (or let pull requests close them with `Closes #n`).
2. **Releases > Draft a new release**: tag `v1.2.1-<you>`, **Generate release notes**, **Publish**.
3. Check the milestone and the project Insights.

**You should see:** a release whose notes list your merged pull requests; the milestone % complete has gone up.

---

## Clean up
- Databricks: **Apps > shelfsense-dev > Stop**. Optionally drop the schema: `DROP SCHEMA workspace.shelfsense_dev CASCADE`.
- GitHub: delete the token secret if you created one, and revoke the Databricks token (**Settings > Developer > Access tokens**).
