"""Review-budget metrics at the journal entry level.

An auditor reviews the top k entries of a ranking. We report:
  P@k      share of the k reviewed entries that are labeled anomalies
  R_t@k    recall of each anomaly marking within the budget
  TC@k     type coverage: how many markings appear at least once in the top k
  FSR@k    fair-share type recall (Gronewald, Scherer, Mehdiyev, 2026): each
           marking is credited only up to its fair share of the budget, so a list
           that piles hits onto one marking cannot score well
  FHR_t    first-hit rank: how far down the list each marking first appears
  AP       average precision over the full ranking
Ties are broken by ascending file position, as in the benchmark paper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rank_entries(entries: pd.DataFrame) -> pd.DataFrame:
    return entries.sort_values(["score", "position"], ascending=[False, True], kind="mergesort").reset_index(drop=True)


def fair_share_caps(n_t: dict[int, int], k: int) -> dict[int, float]:
    """Water-filling caps: equal share of the budget, small types keep all of theirs,
    the remainder is split among the rest."""
    remaining = float(min(k, sum(n_t.values())))
    caps, left = {}, sorted(n_t.items(), key=lambda kv: kv[1])
    while left:
        share = remaining / len(left)
        t, n = left[0]
        if n <= share:
            caps[t] = float(n)
            remaining -= n
            left.pop(0)
        else:
            for t2, _ in left:
                caps[t2] = share
            break
    return caps


def average_precision(labels_in_rank_order: np.ndarray) -> float:
    y = labels_in_rank_order.astype(float)
    if y.sum() == 0:
        return 0.0
    hits = np.cumsum(y)
    prec = hits / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def evaluate(entries: pd.DataFrame, ks=(100, 1000)) -> dict:
    r = rank_entries(entries)
    y = r["label"].to_numpy()
    m = r["marking"].to_numpy()
    types = sorted(int(t) for t in np.unique(m[y == 1]))
    n_t = {t: int(((m == t) & (y == 1)).sum()) for t in types}

    out = {
        "n_entries": int(len(r)),
        "n_anomalous_entries": int(y.sum()),
        "anomaly_rate": float(y.mean()),
        "AP": average_precision(y),
        "n_per_marking": n_t,
        "first_hit_rank": {},
    }
    for t in types:
        pos = np.flatnonzero((m == t) & (y == 1))
        out["first_hit_rank"][t] = int(pos[0] + 1) if len(pos) else None
    fhr = [v for v in out["first_hit_rank"].values() if v is not None]
    out["full_coverage_budget"] = int(max(fhr)) if len(fhr) == len(types) else None

    for k in ks:
        top_y, top_m = y[:k], m[:k]
        f_t = {t: int(((top_m == t) & (top_y == 1)).sum()) for t in types}
        caps = fair_share_caps(n_t, k)
        fsr = float(np.mean([min(f_t[t], caps[t]) / caps[t] for t in types])) if types else 0.0
        out[f"P@{k}"] = float(top_y.sum() / k)
        out[f"hits@{k}"] = int(top_y.sum())
        out[f"TC@{k}"] = int(sum(f_t[t] >= 1 for t in types))
        out[f"FSR@{k}"] = fsr
        out[f"recall_per_marking@{k}"] = {t: f_t[t] / n_t[t] for t in types}
    return out
