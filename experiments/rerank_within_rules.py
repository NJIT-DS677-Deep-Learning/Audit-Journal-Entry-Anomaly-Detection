"""Fallback claim check: inside each JET rule population, does a detector order the
flagged entries better than the rules themselves?

For each rule population (J1..J4 and 'any rule') and each method that has an
<tag>_entry_scores.csv.gz file, report P@100 when the population is ranked by that
method's score, next to the population's own precision (what reviewing in random order gives).

    python experiments/rerank_within_rules.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from jet.data import load_ledger  # noqa: E402
from jet.rules import rule_flags  # noqa: E402

RES = ROOT / "experiments" / "results"
data = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "raw" / "journal_entries_4203.csv")
df = load_ledger(data)
flags = rule_flags(df).groupby(df["posting_id"]).max()
flags["any_rule"] = flags.any(axis=1)

rows = []
for f in sorted(RES.glob("*_entry_scores.csv.gz")):
    tag = f.name.replace("_entry_scores.csv.gz", "")
    s = pd.read_csv(f, dtype={"posting_id": str}).set_index("posting_id")
    for pop in flags.columns:
        ids = flags.index[flags[pop]]
        sub = s.loc[s.index.intersection(ids)].sort_values(["score", "position"], ascending=[False, True])
        k = min(100, len(sub))
        rows.append({"population": pop, "size": len(sub), "rule_precision": round(sub["label"].mean(), 3),
                     "method": tag, "P@100_inside": round(sub["label"].head(k).mean(), 3)})

tab = pd.DataFrame(rows).pivot_table(index=["population", "size", "rule_precision"], columns="method",
                                      values="P@100_inside").reset_index()
pd.set_option("display.width", 200)
print(tab.to_string(index=False))
tab.to_csv(RES / "rerank_within_rules.csv", index=False)
print(f"\nSaved {RES / 'rerank_within_rules.csv'}")
