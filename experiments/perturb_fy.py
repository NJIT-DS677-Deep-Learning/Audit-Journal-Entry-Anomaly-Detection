"""Perturbation study (component D): robustness probe under distribution shift over time.

One controlled change, the training period. Everything else (architecture, features,
epochs, seed, evaluation set) is held fixed. The evaluation set is always the
fiscal year 2024 journal entries.

  in_period   model fitted on FY2024 and scoring FY2024 (how the claim experiment is run:
              the auditor fits on the year under audit)
  shifted     model fitted on FY2023 only, then scoring FY2024 (a model built last year,
              used this year); scaling and category vocabularies come from FY2023 only
  rules       the four rule JET baseline on FY2024 (needs no training; reference line)

Budgets are scaled to the half size ledger: k = 100 and k = 500 (about 1 percent of FY2024).

    python experiments/perturb_fy.py --condition shifted --seed 0
    python experiments/perturb_fy.py --condition rules
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from jet.data import build_features, entry_table, load_ledger  # noqa: E402
from jet.metrics import evaluate  # noqa: E402
from jet.rules import rule_line_scores  # noqa: E402

TRAIN_YEAR = {"in_period": 2024, "shifted": 2023}
EVAL_YEAR = 2024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["in_period", "shifted", "rules"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--data", default=str(ROOT / "data" / "raw" / "journal_entries_4203.csv"))
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results" / "perturbation"))
    args = ap.parse_args()

    t0 = time.time()
    df = load_ledger(args.data)
    year = df.groupby("posting_id")["posting_date"].transform("min").dt.year.to_numpy()
    eval_mask = year == EVAL_YEAR
    print(f"Condition {args.condition}, seed {args.seed}: evaluating {int(eval_mask.sum()):,} FY{EVAL_YEAR} lines")

    extra = {}
    if args.condition == "rules":
        scores = rule_line_scores(df, "rules_amount")
    else:
        from jet.model import train_and_score
        train_mask = year == TRAIN_YEAR[args.condition]
        fs = build_features(df, fit_mask=train_mask)
        unseen = {n: float((fs.categorical[eval_mask, i] == fs.vocab[n].index("<rare>")).mean())
                  for i, n in enumerate(fs.categorical_names)}
        print(f"Training on FY{TRAIN_YEAR[args.condition]}: {int(train_mask.sum()):,} lines; "
              f"share of FY{EVAL_YEAR} values mapped to <rare>: {unseen}")
        scores, _, history = train_and_score(fs.numeric, fs.categorical, fs.cardinalities, seed=args.seed,
                                             epochs=args.epochs, train_mask=train_mask)
        extra = {"train_year": TRAIN_YEAR[args.condition], "loss_history": history, "rare_share_eval": unseen}

    sub = df[eval_mask]
    entries = entry_table(sub, scores[eval_mask])
    m = evaluate(entries, ks=(100, 500))
    m.update({"condition": args.condition, "seed": args.seed, "eval_year": EVAL_YEAR,
              "runtime_sec": round(time.time() - t0, 1), **extra})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.condition if args.condition == "rules" else f"{args.condition}_seed{args.seed}"
    (out / f"{tag}.json").write_text(json.dumps(m, indent=2, default=str))
    print(f"{tag}: P@100={m['P@100']:.3f}  P@500={m['P@500']:.3f}  FSR@500={m['FSR@500']:.3f}  "
          f"TC@500={m['TC@500']}  AP={m['AP']:.3f}  ({m['runtime_sec']}s)")


if __name__ == "__main__":
    main()
