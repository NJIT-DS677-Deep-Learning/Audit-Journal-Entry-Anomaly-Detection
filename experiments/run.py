"""Run one detector on the ledger and save its review-budget metrics.

Examples (from the project root):
    python experiments/run.py --method rules_amount
    python experiments/run.py --method ae_emb --seed 0
    python experiments/run.py --method knn
    python experiments/run.py --method ae_emb --data data/mock/mock_ledger_FOR_TESTING_ONLY.csv --epochs 3

Writes experiments/results/<tag>.json (metrics) and <tag>_top1000.csv (the review list).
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

from jet.data import MARKING_NAMES, build_features, entry_table, load_ledger  # noqa: E402
from jet.metrics import evaluate, rank_entries  # noqa: E402
from jet.rules import rule_line_scores  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "raw" / "journal_entries_4203.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["rules_count", "rules_amount", "ae_emb", "knn", "knn_paper"])
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--tag", default=None, help="name for the output files")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results"))
    args = ap.parse_args()

    if not Path(args.data).exists():
        sys.exit(f"Data file not found: {args.data}\nSee data/raw/README.md for the download step.")

    t0 = time.time()
    df = load_ledger(args.data)
    print(f"Loaded {len(df):,} posting lines, {df['posting_id'].nunique():,} journal entries")

    extra = {}
    if args.method.startswith("rules"):
        scores = rule_line_scores(df, args.method)
    else:
        fs = build_features(df)
        print(f"Features: {len(fs.numeric_names)} numeric {fs.numeric_names}")
        print(f"          {len(fs.categorical_names)} categorical {dict(zip(fs.categorical_names, fs.cardinalities))}")
        if args.method == "ae_emb":
            from jet.model import train_and_score
            scores, field_losses, history = train_and_score(
                fs.numeric, fs.categorical, fs.cardinalities, seed=args.seed, epochs=args.epochs,
                batch_size=args.batch_size, latent=args.latent)
            names = fs.numeric_names + fs.categorical_names
            top_field = np.array(names)[field_losses.argmax(axis=1)]
            df["top_field"] = top_field
            extra["loss_history"] = history
        elif args.method == "knn":
            from jet.knn import knn_scores
            scores = knn_scores(fs.numeric, fs.categorical, fs.cardinalities)
        else:
            from jet.knn import knn_from_matrix, knn_paper_encoding
            scores = knn_from_matrix(knn_paper_encoding(df, fs))

    entries = entry_table(df, scores)
    metrics = evaluate(entries)
    metrics.update({"method": args.method, "seed": args.seed, "epochs": args.epochs,
                    "data": Path(args.data).name, "runtime_sec": round(time.time() - t0, 1), **extra})

    tag = args.tag or (f"{args.method}_seed{args.seed}" if args.method in ("ae_emb",) else args.method)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps(metrics, indent=2, default=str))

    entries[["posting_id", "score", "label", "marking", "position"]].to_csv(
        out / f"{tag}_entry_scores.csv.gz", index=False)

    top = rank_entries(entries).head(1000).copy()
    top.insert(0, "rank", np.arange(1, len(top) + 1))
    top["marking_name"] = top["marking"].map(MARKING_NAMES)
    if "top_field" in df:
        line_score_idx = df.assign(s=scores).groupby("posting_id")["s"].idxmax()
        reason = df.loc[line_score_idx.values, ["posting_id", "top_field"]]
        top = top.merge(reason, on="posting_id", how="left")
    top.to_csv(out / f"{tag}_top1000.csv", index=False)

    print(f"\n{args.method}  P@100={metrics['P@100']:.3f}  P@1000={metrics['P@1000']:.3f}  "
          f"FSR@1000={metrics['FSR@1000']:.3f}  TC@1000={metrics['TC@1000']}  AP={metrics['AP']:.3f}  "
          f"({metrics['runtime_sec']}s)")
    print(f"Saved {out / (tag + '.json')}")


if __name__ == "__main__":
    main()
