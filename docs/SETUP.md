# ShelfSense lab: setup checklist (about 30 minutes)

Do this before the session. You need a laptop with a modern browser. No installs are needed for the core lab.

## 1. Accounts
- [ ] **GitHub account** (free): sign up at github.com. Turn on two-factor authentication.
- [ ] **Databricks Free Edition** (free): sign up at databricks.com/learn/free-edition with Google, Microsoft or email.
      Open the workspace once and check you see **Workspace**, **Catalog** and **Jobs & Pipelines** in the left menu.

## 2. Your own copy of the code
- [ ] Open the template repository link from your instructor and click **Use this template > Create a new repository**.
- [ ] Owner: you. Name: `shelfsense-lab`. Visibility: **Public** is simplest (Databricks can clone it without a credential);
      **Private** also works but needs step 3b.
- [ ] Open the **Actions** tab. If asked, click **I understand my workflows, go ahead and enable them**.
- [ ] Make any small edit on `main` (for example a line in README.md) and commit. Within about 3 minutes the **CI** run shows a green tick.
      The **Deploy** workflow is skipped until lab 13; that is expected.

## 3. Connect Databricks to your repository
- [ ] In Databricks: **Workspace > (your user folder) > Create > Git folder**.
- [ ] Paste `https://github.com/<you>/shelfsense-lab.git`. Provider: GitHub. Click **Create Git folder**.
- [ ] 3b, private repositories only: choose **Link Git account** and approve the GitHub sign-in yourself. Never paste someone else's token.
- [ ] Check the folder shows `notebooks`, `src`, `tests`, `app.py` and `databricks.yml`.

## 4. Smoke test (5 minutes)
- [ ] Open `notebooks/00_eda_profiling`, choose **Serverless** in the compute menu, click **Run all**.
- [ ] The first cell prints `{'rows': 7345, 'columns': 8, 'skus': 10, ...}` (counts can differ slightly by date). If it does, you are ready.

## Rules of the road
- Use **your own** repository and workspace. Free Edition is one person per workspace and has a daily compute quota.
- Never commit tokens or passwords. Secrets go in **GitHub > Settings > Secrets and variables**, only in lab 13.
- Stop what you start: Databricks Apps run until stopped (Free Edition stops them after 24 hours).

## If something goes wrong
| Symptom | Fix |
|---|---|
| CI red with `ModuleNotFoundError: shelfsense` | The `src/` folder is missing from your repo. Copy it from the template. |
| Git folder asks for authentication | Your repo is private: use **Link Git account** (step 3b) or make the repo public. |
| Notebook says no compute | Pick **Serverless** in the compute menu at the top right of the notebook. |
| `dbutils.data.summarize() is not supported on serverless` | You have an old copy (v1.2.0). Use v1.2.1 from the template. |
| Quota or "usage limit" message | Wait until the next day, or keep runs short. |
