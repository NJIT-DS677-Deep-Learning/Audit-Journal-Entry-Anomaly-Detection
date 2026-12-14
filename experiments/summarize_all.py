"""Collect every result file into the tables used by the report.

    python experiments/summarize_all.py

Writes experiments/results/summary_claim.csv, summary_per_marking.csv,
summary_perturbation.csv, and prints them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from jet.data import MARKING_NAMES  # noqa: E402

RES = ROOT / "experiments" / "results"
pd.set_option("display.width", 220)


def load(paths):
    return [json.loads(p.read_text()) for p in paths]


def mean_std(df, cols):
    g = df.groupby("method")[cols]
    out = g.mean().round(3).astype(str) + " ± " + g.std(ddof=1).fillna(0).round(3).astype(str)
    out["runs"] = g.size()
    return out


# claim experiment: whole ledger
rows = []
for m in load(sorted(RES.glob("*.json"))):
    rows.append({"method": m["method"], "seed": m.get("seed"), **{k: m[k] for k in
                 ["P@100", "P@1000", "hits@100", "hits@1000", "FSR@1000", "TC@1000", "AP"]},
                 "full_coverage_budget": m.get("full_coverage_budget")})
claim = pd.DataFrame(rows)
print("CLAIM (whole ledger), per run:\n", claim.to_string(index=False), "\n")
summ = mean_std(claim, ["P@100", "P@1000", "hits@1000", "FSR@1000", "TC@1000", "AP"])
print("CLAIM, mean ± std over runs:\n", summ.to_string(), "\n")
summ.to_csv(RES / "summary_claim.csv")

# per marking recall at 1,000
pm = []
for m in load(sorted(RES.glob("*.json"))):
    for t, v in m["recall_per_marking@1000"].items():
        pm.append({"method": m["method"], "seed": m.get("seed"), "marking": MARKING_NAMES[int(t)], "recall@1000": v})
pm = pd.DataFrame(pm).groupby(["marking", "method"])["recall@1000"].mean().unstack().round(2)
print("Recall per marking at 1,000 (mean over runs):\n", pm.to_string(), "\n")
pm.to_csv(RES / "summary_per_marking.csv")

# perturbation
pdir = RES / "perturbation"
if pdir.exists():
    prow = []
    for m in load(sorted(pdir.glob("*.json"))):
        prow.append({"method": m["condition"], "seed": m["seed"], **{k: m[k] for k in
                     ["P@100", "P@500", "hits@500", "FSR@500", "TC@500", "AP"]},
                     **{f"R500 {MARKING_NAMES[int(t)]}": v for t, v in m["recall_per_marking@500"].items()}})
    pert = pd.DataFrame(prow)
    ps = mean_std(pert, ["P@100", "P@500", "hits@500", "FSR@500", "TC@500", "AP"])
    print("PERTURBATION (FY2024 entries), mean ± std:\n", ps.to_string(), "\n")
    ps.to_csv(RES / "summary_perturbation.csv")
    rc = [c for c in pert.columns if c.startswith("R500")]
    print("Perturbation recall per marking at 500 (mean):\n",
          pert.groupby("method")[rc].mean().round(2).T.to_string())
    pert.to_csv(RES / "perturbation_runs.csv", index=False)
