"""Builds demo/demo.ipynb (run once; the notebook is what gets committed, with outputs).

    python demo/build_demo.py
    jupyter nbconvert --to notebook --execute --inplace demo/demo.ipynb
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Demo: AI enabled journal entry testing

**The question.** Auditors test journal entries with fixed rules (very high amounts, high cash payments,
late entries, weekend or after hours postings). The rules return long lists of mostly normal entries, and an
auditor can only review a small slice. This notebook shows, step by step, how a deep autoencoder ranks
journal entries for review, and compares its review list with the rule based one.

**Input.** A general ledger: one row per posting line (account, amount, debit or credit, user, dates, ...).
Several lines with the same `posting_id` form one journal entry.

**Output.** A ranked review list of journal entries, most suspicious first, with the field that made each
entry look unusual. We then count how many truly anomalous entries land in the first *k* entries reviewed.

**Data.** DIB General Ledger Data (Gronewald et al., 2026, CC BY 4.0), a synthetic ledger with labeled anomalies.
Put `journal_entries_4203.csv` in `data/raw/` first (see `data/raw/README.md`).

Runtime: about 1 to 2 minutes on a laptop CPU (the demo trains for 10 epochs; the report uses 30 epochs and 5 seeds)."""),
code("""import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "demo" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from jet.data import load_ledger, build_features, entry_table, MARKING_NAMES, RULE_COLS
from jet.rules import rule_flags, rule_line_scores
from jet.model import train_and_score
from jet.metrics import evaluate, rank_entries
pd.set_option("display.width", 160, "display.max_columns", 30)"""),
md("## Step 1. Load the ledger and look at one journal entry"),
code("""df = load_ledger(str(ROOT / "data" / "raw" / "journal_entries_4203.csv"))
print(f"{len(df):,} posting lines in {df['posting_id'].nunique():,} journal entries")
print(f"{df.groupby('posting_id')['label'].max().sum()} entries are labeled anomalies "
      f"({df.groupby('posting_id')['label'].max().mean():.2%})")
cols = ["posting_id", "posting_date", "entered_date", "gl_account", "gl_account_name", "amount", "cd_flag", "user", "text"]
df[df.posting_id == df.posting_id.iloc[0]][cols]"""),
md("""The labels (`label`, `marking`) are only used to **score** the methods at the end. Neither the rules nor the
model ever see them. The anomaly types (markings) are:"""),
code("""ent = df.groupby("posting_id").agg(label=("label", "max"), marking=("marking", "max"))
ent[ent.label == 1].marking.map(MARKING_NAMES).value_counts().sort_index().to_frame("entries")"""),
md("""## Step 2. The baseline: rule based journal entry testing (the current practice)

Four classic rules flag entries. An exception list has no natural order, so we rank entries by how many rules
they trip and break ties by the largest amount, which gives the baseline a fair chance."""),
code("""flags = rule_flags(df).groupby(df["posting_id"]).max()
flags["label"] = ent["label"]
summary = pd.DataFrame({r: {"entries flagged": int(flags[r].sum()), "true anomalies among them": int(flags.label[flags[r]].sum()),
                            "precision": round(flags.label[flags[r]].mean(), 3)} for r in flags.columns if r.startswith("J")}).T
summary"""),
code("""rule_entries = entry_table(df, rule_line_scores(df, "rules_amount"))
rule_metrics = evaluate(rule_entries)
print(f"Rules: {rule_metrics['hits@100']} anomalies in the top 100, {rule_metrics['hits@1000']} in the top 1,000")"""),
md("""## Step 3. Turn each posting line into model input

Numeric fields (log amount, entry lag, document lag, hour and weekday as sine and cosine, line count) are
standardized. Categorical fields (account, contra account, user, debit or credit, tax code) get **learned
embeddings**. The ledger's precomputed rule columns are deliberately **not** model inputs: the anomalies were
injected into those rule populations, so using them would leak the answer."""),
code("""fs = build_features(df)
print("numeric:", fs.numeric_names)
print("categorical (number of values):", dict(zip(fs.categorical_names, fs.cardinalities)))
print("excluded rule columns:", RULE_COLS)"""),
md("""## Step 4. Train the embedding autoencoder (no labels)

The autoencoder compresses each line to 8 numbers and tries to rebuild it (encoder 64 → 32 → 8, symmetric
decoder, squared error for numeric fields, cross entropy for each categorical field). Lines it rebuilds badly
look unusual. An entry is as suspicious as its most suspicious line."""),
code("""line_scores, field_losses, history = train_and_score(fs.numeric, fs.categorical, fs.cardinalities,
                                                     seed=0, epochs=10, log_every=2)
plt.figure(figsize=(5, 3)); plt.plot(range(1, len(history) + 1), history, color="#257de0", lw=2)
plt.xlabel("epoch"); plt.ylabel("mean reconstruction loss"); plt.title("Training loss"); plt.tight_layout(); plt.show()"""),
md("## Step 5. The output: a ranked review list with reasons"),
code("""names = np.array(fs.numeric_names + fs.categorical_names)
df["score"], df["reason"] = line_scores, names[field_losses.argmax(axis=1)]
ae_entries = entry_table(df, line_scores)
top = rank_entries(ae_entries).head(15)
worst_line = df.loc[df.groupby("posting_id")["score"].idxmax(), ["posting_id", "gl_account_name", "amount", "user", "reason"]]
top = top.merge(worst_line, on="posting_id")
top["truth"] = top["marking"].map(MARKING_NAMES)
top[["posting_id", "score", "gl_account_name", "amount", "user", "reason", "truth"]]"""),
md("## Step 6. Compare the two review lists"),
code("""ae_metrics = evaluate(ae_entries)
pd.DataFrame({
    "Rules (baseline)": {k: rule_metrics[k] for k in ["hits@100", "hits@1000", "P@1000", "FSR@1000", "TC@1000"]},
    "Autoencoder (demo, 10 epochs)": {k: ae_metrics[k] for k in ["hits@100", "hits@1000", "P@1000", "FSR@1000", "TC@1000"]},
}).round(3)"""),
code("""ks = np.arange(10, 2001, 10)
def hits_curve(entries):
    y = rank_entries(entries)["label"].to_numpy()
    return np.cumsum(y)[ks - 1]
plt.figure(figsize=(6, 3.5))
plt.plot(ks, hits_curve(rule_entries), color="#f47230", lw=2, label="Rules (baseline)")
plt.plot(ks, hits_curve(ae_entries), color="#257de0", lw=2, label="Autoencoder")
plt.axvline(1000, color="#999999", lw=1, ls=":")
plt.xlabel("entries reviewed (k)"); plt.ylabel("anomalies found"); plt.legend(frameon=False)
plt.title("Anomalies found as the auditor reviews down each list"); plt.tight_layout(); plt.show()"""),
code("""per_type = pd.DataFrame({
    "Rules": {MARKING_NAMES[int(t)]: v for t, v in rule_metrics["recall_per_marking@1000"].items()},
    "Autoencoder": {MARKING_NAMES[int(t)]: v for t, v in ae_metrics["recall_per_marking@1000"].items()},
}).round(2)
per_type"""),
md("""## What this shows

* The rule list reaches more anomalies in the first 1,000 entries, because most anomaly types in this ledger
  were injected inside the rule populations.
* The autoencoder finds a type the rules almost entirely miss: payments rerouted to a rarely used bank
  account (M7), and it gives a reason for each flag.
* The full results (30 epochs, 5 seeds, the replication against published numbers, and the fiscal year
  shift study) are in the report and in `experiments/results/`."""),
]
nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "demo/demo.ipynb")
print("wrote demo/demo.ipynb")
