"""Load backlog.csv into your GitHub repository: labels, milestone, issues and sub-issue links.

Optional shortcut for lab step 3. Doing it by hand in the browser teaches more; use this
when time is short, or to reset a demo repository.

Needs the GitHub CLI, signed in as you:   gh auth login
Run from the repository folder:

    python scripts/create_backlog.py --repo <your-user>/<your-repo> --dry-run   # show what it would do
    python scripts/create_backlog.py --repo <your-user>/<your-repo>             # do it

Issue types (Feature, Task) are set when the repository supports them; otherwise the
script carries on with labels only.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import date, timedelta
from pathlib import Path

LABELS = {
    "epic": ("653092", "Large business outcome spanning several features"),
    "feature": ("3FB8AE", "Shippable capability inside an epic"),
    "user-story": ("D9A539", "As a <user>, I want <goal>, so that <benefit>"),
}
MILESTONE = "v1.2.1 - MVP forecast release"


def gh(args: list[str], payload: dict | None, dry: bool) -> dict:
    """Call `gh api`; in dry-run mode print the call and return a fake response."""
    if dry:
        print("gh api", " ".join(args), json.dumps(payload) if payload else "")
        return {"number": 0, "id": 0}
    cmd = ["gh", "api", *args]
    if payload is not None:
        cmd += ["--input", "-"]
    out = subprocess.run(cmd, input=json.dumps(payload) if payload else None,
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip())
    return json.loads(out.stdout or "{}")


def body_for(row: dict) -> str:
    parts = [row["body"], ""]
    if row["acceptance_criteria"]:
        parts += ["### Acceptance criteria"]
        parts += [f"- [ ] {c.strip()}" for c in row["acceptance_criteria"].split("|")]
        parts += [""]
    parts += ["### Where the work happens",
              f"- **GitHub:** {row['github_use']}",
              f"- **Databricks Free Edition:** {row['databricks_use']}"]
    if row["estimate"]:
        parts += ["", f"Estimate: {row['estimate']} points · Planned for: {row['iteration']}"]
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="owner/name")
    ap.add_argument("--csv", default=str(Path(__file__).resolve().parents[1] / "backlog.csv"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    r = f"repos/{a.repo}"

    for name, (color, desc) in LABELS.items():
        try:
            gh([f"{r}/labels", "-X", "POST"], {"name": name, "color": color, "description": desc}, a.dry_run)
        except RuntimeError as e:
            print(f"label {name}: {e} (skipped)")

    due = (date.today() + timedelta(days=14)).isoformat() + "T23:59:59Z"
    ms = gh([f"{r}/milestones", "-X", "POST"], {"title": MILESTONE, "due_on": due}, a.dry_run)
    milestone = ms.get("number")

    issues: dict[str, dict] = {}
    rows = list(csv.DictReader(open(a.csv, newline="", encoding="utf-8")))
    for row in rows:
        payload = {"title": row["title"], "body": body_for(row), "labels": [row["label"]], "milestone": milestone}
        if row["issue_type"]:
            payload["type"] = row["issue_type"]
        try:
            issue = gh([f"{r}/issues", "-X", "POST"], payload, a.dry_run)
        except RuntimeError:
            payload.pop("type", None)  # repository without issue types
            issue = gh([f"{r}/issues", "-X", "POST"], payload, a.dry_run)
        issues[row["key"]] = issue
        print(f"{row['key']}: #{issue.get('number')} {row['title']}")

    for row in rows:
        if row["parent_key"]:
            parent, child = issues[row["parent_key"]], issues[row["key"]]
            gh([f"{r}/issues/{parent['number']}/sub_issues", "-X", "POST"], {"sub_issue_id": child["id"]}, a.dry_run)
    print("Done. Next: create the project from the Team planning template (lab step 4).")


if __name__ == "__main__":
    main()
