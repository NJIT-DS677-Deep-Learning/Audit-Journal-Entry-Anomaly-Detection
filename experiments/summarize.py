"""Collect every results/*.json into one comparison table (mean and std over seeds).

    python experiments/summarize.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
res_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiments" / "results"

rows = []
for p in sorted(res_dir.glob("*.json")):
    m = json.loads(p.read_text())
    rows.append({k: m.get(k) for k in ["method", "seed", "data", "P@100", "P@1000", "hits@1000", "FSR@1000",
                                       "TC@1000", "AP", "full_coverage_budget", "runtime_sec"]})
if not rows:
    sys.exit(f"No result files in {res_dir}")

df = pd.DataFrame(rows)
num = ["P@100", "P@1000", "hits@1000", "FSR@1000", "TC@1000", "AP"]
summary = df.groupby(["data", "method"])[num].agg(["mean", "std", "count"]).round(3)
pd.set_option("display.width", 200)
print(df.to_string(index=False))
print("\nMean (std) over seeds:\n")
print(summary.to_string())
summary.to_csv(res_dir / "summary.csv")
print(f"\nSaved {res_dir / 'summary.csv'}")
