"""First look at the ledger: size, anomaly counts per marking, rule populations,
and how precise each JET rule is on its own. Run this first after downloading.

    python experiments/explore_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from jet.data import MARKING_NAMES, RULE_COLS, load_ledger  # noqa: E402
from jet.rules import rule_flags  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "raw" / "journal_entries_4203.csv")
df = load_ledger(path)
pd.set_option("display.width", 200)

print(f"File: {path}")
print(f"Posting lines: {len(df):,}   Journal entries: {df['posting_id'].nunique():,}   Columns: {len(df.columns) - 1}")
print(f"Columns: {[c for c in df.columns if c != 'position']}\n")
if "posting_date" in df:
    print(f"Posting dates: {df['posting_date'].min().date()} to {df['posting_date'].max().date()}")
print(f"Accounts: {df['gl_account'].nunique()}   Users: {df['user'].nunique() if 'user' in df else 'n/a'}\n")

ent = df.groupby("posting_id").agg(label=("label", "max"), marking=("marking", "max"))
counts = ent[ent.label == 1].marking.map(MARKING_NAMES).value_counts().sort_index()
print(f"Anomalous entries: {int(ent.label.sum())} ({ent.label.mean():.2%})")
print(counts.to_string(), "\n")

print("Rule attribute value counts (these are NOT model features):")
for c in RULE_COLS:
    if c in df:
        print(f"  {c}: {df[c].value_counts(dropna=False).to_dict()}")

flags = rule_flags(df).groupby(df["posting_id"]).max()
flags["label"] = ent["label"]
print("\nEach JET rule on its own (entry level):")
for c in [c for c in flags.columns if c.startswith("J")]:
    pop = flags[flags[c]]
    print(f"  {c:16s} population {len(pop):7,}  anomalies {int(pop.label.sum()):4d}  precision {pop.label.mean():.3f}")
anyrule = flags[[c for c in flags.columns if c.startswith("J")]].any(axis=1)
print(f"  {'any rule':16s} population {int(anyrule.sum()):7,}  anomalies {int(flags.label[anyrule].sum()):4d}  "
      f"precision {flags.label[anyrule].mean():.3f}")
print(f"  anomalies outside every rule population: {int(flags.label[~anyrule].sum())}")
