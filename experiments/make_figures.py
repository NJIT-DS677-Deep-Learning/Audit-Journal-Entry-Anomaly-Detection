"""Figures for the report, saved to report/figures/.

    python experiments/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import textwrap  # noqa: E402


def wrap(label):
    return "\n".join(textwrap.wrap(label, 11))
import pandas as pd  # noqa: E402

from jet.data import MARKING_NAMES  # noqa: E402

RES = ROOT / "experiments" / "results"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, GREY, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def ranked_labels(path):
    s = pd.read_csv(path)
    return s.sort_values(["score", "position"], ascending=[False, True], kind="mergesort")["label"].to_numpy()


# Figure 1: anomalies found vs entries reviewed
ks = np.arange(1, 3001)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ae = np.array([np.cumsum(ranked_labels(p))[: len(ks)] for p in sorted(RES.glob("ae_emb_seed*_entry_scores.csv.gz"))])
ax.fill_between(ks, ae.min(0), ae.max(0), color=BLUE, alpha=0.18, lw=0)
ax.plot(ks, ae.mean(0), color=BLUE, lw=2, label=f"Embedding autoencoder (mean of {len(ae)} seeds, band = min to max)")
for f, c, lab, ls in [("rules_amount", ORANGE, "Rules, ties by amount (baseline)", "-"),
                      ("rules_count", ORANGE, "Rules, ties in file order", "--"),
                      ("knn", AQUA, "kNN, project features", "-"),
                      ("knn_paper", AQUA, "kNN, benchmark encoding (replication)", "--")]:
    p = RES / f"{f}_entry_scores.csv.gz"
    if p.exists():
        ax.plot(ks, np.cumsum(ranked_labels(p))[: len(ks)], color=c, lw=2, ls=ls, label=lab)
ax.plot(ks, ks * 850 / 102429, color=GREY, lw=1, ls=":", label="Random order")
ax.axvline(1000, color=GREY, lw=0.8)
ax.text(1020, 20, "budget k = 1,000", color=TEXT2, fontsize=8)
ax.set_xlabel("Journal entries reviewed (k)")
ax.set_ylabel("Labeled anomalies found")
ax.set_xlim(0, 3000); ax.set_ylim(0, None)
ax.legend(loc="upper center", fontsize=7, ncol=2, bbox_to_anchor=(0.5, -0.17))
fig.savefig(FIG / "fig1_hits_vs_budget.png"); plt.close(fig)

# Figure 2: recall per anomaly type at k = 1,000
pm = pd.read_csv(RES / "summary_per_marking.csv").set_index("marking")
order = [MARKING_NAMES[i] for i in range(1, 9)]
pm = pm.reindex(order)
cols = [("rules_amount", "Rules (baseline)", ORANGE), ("ae_emb", "Autoencoder (5 seed mean)", BLUE), ("knn", "kNN, project features", AQUA)]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
w, x = 0.26, np.arange(len(order))
for j, (c, lab, col) in enumerate(cols):
    if c in pm:
        ax.bar(x + (j - 1) * w, pm[c].fillna(0), width=w - 0.03, color=col, label=lab)
ax.set_xticks(x, [wrap(o) for o in order], fontsize=7)
ax.set_ylabel("Recall within the first 1,000 entries")
ax.set_ylim(0, 1.05)
ax.legend(loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.13))
fig.savefig(FIG / "fig2_recall_per_type.png"); plt.close(fig)

# Figure 3: perturbation study
runs = RES / "perturbation_runs.csv"
if runs.exists():
    pr = pd.read_csv(runs)
    metrics = ["P@100", "P@500", "FSR@500"]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7))
    for ax, m in zip(axes, metrics):
        for i, (cond, lab, col) in enumerate([("in_period", "Trained on FY2024", BLUE), ("shifted", "Trained on FY2023", "#6a4ce2")]):
            v = pr.loc[pr.method == cond, m].to_numpy()
            ax.bar(i, v.mean(), width=0.6, color=col)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color=TEXT, capsize=3, lw=1)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=9, color=TEXT, zorder=3)
        r = pr.loc[pr.method == "rules", m]
        if len(r):
            ax.axhline(r.iloc[0], color=ORANGE, lw=1.5, ls="--")
        ax.set_xticks([0, 1], ["FY2024\n(in period)", "FY2023\n(shifted)"], fontsize=7.5)
        ax.set_title(m, fontsize=9, color=TEXT)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("Score on FY2024 entries")
    fig.legend(handles=[plt.Line2D([], [], color=ORANGE, ls="--", lw=1.5, label="Rules on FY2024"),
                        plt.Line2D([], [], color=TEXT, marker="o", ls="", ms=3, label="one seed")],
               loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(FIG / "fig3_perturbation.png"); plt.close(fig)

    # Figure 4: per type recall at 500, in period vs shifted
    rc = [c for c in pr.columns if c.startswith("R500")]
    t = pr.groupby("method")[rc].mean().T
    t.index = [i.replace("R500 ", "") for i in t.index]
    t = t.reindex([o for o in order if o in t.index])
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(t))
    for j, (cond, lab, col) in enumerate([("rules", "Rules on FY2024", ORANGE), ("in_period", "Trained on FY2024", BLUE),
                                          ("shifted", "Trained on FY2023", "#6a4ce2")]):
        if cond in t:
            ax.bar(x + (j - 1) * w, t[cond], width=w - 0.03, color=col, label=lab)
    ax.set_xticks(x, [wrap(o) for o in t.index], fontsize=7)
    ax.set_ylabel("Recall within first 500 FY2024 entries")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.14))
    fig.savefig(FIG / "fig4_perturbation_per_type.png"); plt.close(fig)

print("figures:", sorted(p.name for p in FIG.glob("*.png")))
