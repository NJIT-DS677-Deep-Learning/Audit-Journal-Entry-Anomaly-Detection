"""Load the DIB General Ledger Data and turn posting lines into model features.

Schema (Gronewald et al., 2026, Data in Brief, Table 1), one row per posting line:
    posting_id, document_date, posting_date, entered_date, gl_account,
    gl_account_name, amount, cd_flag, user, tax_rate, ref_id, text,
    promptly, weekend, nwh, label, marking, top_n, high_cash

Feature policy, following the data paper's recommendation:
  * the precomputed JET rule attributes (promptly, weekend, nwh, top_n,
    high_cash) are NOT model features, because six of the eight anomaly
    markings were injected into exactly those rule populations;
  * label and marking are never features (they are the answer key).
The rule attributes are still used, separately, by the rule baseline.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

RULE_COLS = ["promptly", "weekend", "nwh", "top_n", "high_cash"]
LABEL_COLS = ["label", "marking"]
DATE_COLS = ["document_date", "posting_date", "entered_date"]

MARKING_NAMES = {
    0: "normal",
    1: "M1 high amount",
    2: "M2 high cash disbursement",
    3: "M3 delayed entry",
    4: "M4 very delayed entry",
    5: "M5 non-working hours",
    6: "M6 weekend",
    7: "M7 shadow bank account",
    8: "M8 cross-linked clearing",
}


def load_ledger(path: str) -> pd.DataFrame:
    """Read the CSV, parse dates, keep file order as `position`."""
    with open(path, encoding="utf-8-sig") as fh:
        header = fh.readline()
    sep = ";" if header.count(";") > header.count(",") else ","   # the Zenodo file uses ";"
    df = pd.read_csv(
        path,
        sep=sep,
        encoding="utf-8-sig",
        dtype={"posting_id": str, "gl_account": str, "user": str, "ref_id": str, "cd_flag": str},
        low_memory=False,
    )
    missing = [c for c in ["posting_id", "amount", "gl_account", "label", "marking"] if c not in df.columns]
    if missing:
        raise ValueError(f"Unexpected file layout, missing columns: {missing}")
    for c in DATE_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", dayfirst=False)
    df["position"] = np.arange(len(df))
    df["label"] = df["label"].fillna(0).astype(int)
    df["marking"] = df["marking"].fillna(0).astype(int)
    return df


def _contra_account(df: pd.DataFrame) -> pd.Series:
    """Account of the largest-amount line on the opposite side of the same entry."""
    abs_amt = df["amount"].abs()
    side = df["cd_flag"].fillna("?").str.upper().str[0]
    tmp = pd.DataFrame({"pid": df["posting_id"], "side": side, "abs_amt": abs_amt, "acct": df["gl_account"]})
    idx = tmp.groupby(["pid", "side"])["abs_amt"].idxmax()
    top = tmp.loc[idx.values, ["pid", "side", "acct"]]
    lookup = {(p, s): a for p, s, a in top.itertuples(index=False)}
    opposite = {"D": "C", "C": "D"}
    return pd.Series(
        [lookup.get((p, opposite.get(s, "?")), "<none>") for p, s in zip(tmp["pid"], tmp["side"])],
        index=df.index,
    )


@dataclass
class FeatureSet:
    numeric: np.ndarray                      # (n_lines, n_numeric), standardized float32
    categorical: np.ndarray                  # (n_lines, n_cat), int64 codes
    numeric_names: list[str]
    categorical_names: list[str]
    cardinalities: list[int]
    vocab: dict[str, list[str]] = field(default_factory=dict)


def build_features(df: pd.DataFrame, rare_min_count: int = 5, fit_mask=None) -> FeatureSet:
    """Line-level features; nothing here reads the labels.

    By default the scaling and category vocabularies are fitted on the whole ledger
    (transductive, as an auditor examines the client's books). With `fit_mask`, they are
    fitted only on those rows (for example fiscal year 2023), and categories never seen
    there map to "<rare>", so a model trained on one year can score the next year honestly."""
    fit = np.ones(len(df), dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    num = pd.DataFrame(index=df.index)
    num["log_abs_amount"] = np.log1p(df["amount"].abs())
    if "tax_rate" in df:
        num["tax_rate"] = df["tax_rate"].fillna(0.0)
    if {"entered_date", "posting_date"} <= set(df.columns):
        num["entry_lag_days"] = (df["entered_date"].dt.normalize() - df["posting_date"]).dt.days.fillna(0).clip(-60, 120)
    if {"posting_date", "document_date"} <= set(df.columns):
        num["doc_lag_days"] = (df["posting_date"] - df["document_date"]).dt.days.fillna(0).clip(-60, 120)
    if "entered_date" in df:
        hour = df["entered_date"].dt.hour.fillna(12) + df["entered_date"].dt.minute.fillna(0) / 60.0
        wday = df["entered_date"].dt.weekday.fillna(2)
        num["hour_sin"], num["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
        num["wday_sin"], num["wday_cos"] = np.sin(2 * np.pi * wday / 7), np.cos(2 * np.pi * wday / 7)
    if "ref_id" in df:
        ref = df["ref_id"].fillna("0").astype(str).str.strip()
        num["has_ref"] = (~ref.isin(["0", "", "nan"])).astype(float)   # "0" means no cleared posting
    num["entry_n_lines"] = df.groupby("posting_id")["posting_id"].transform("size").astype(float)

    mu, sd = num[fit].mean(), num[fit].std().replace(0, 1.0)
    numeric = ((num - mu) / sd).to_numpy(dtype=np.float32)

    cats = pd.DataFrame(index=df.index)
    cats["gl_account"] = df["gl_account"].fillna("<na>")
    cats["contra_account"] = _contra_account(df)
    cats["user"] = df["user"].fillna("<na>") if "user" in df else "<na>"
    cats["cd_flag"] = df["cd_flag"].fillna("<na>") if "cd_flag" in df else "<na>"
    if "tax_rate" in df:
        cats["tax_code"] = df["tax_rate"].round(4).astype(str)

    codes, cards, vocab = [], [], {}
    for c in cats.columns:
        s = cats[c].astype(str)
        counts = s[fit].value_counts()
        keep = set(counts.index[counts >= rare_min_count])
        s = s.where(s.isin(keep), "<rare>")
        cat = pd.Categorical(s, categories=sorted(keep | {"<rare>"}))
        codes.append(cat.codes.astype(np.int64))
        cards.append(len(cat.categories))
        vocab[c] = list(cat.categories)
    categorical = np.stack(codes, axis=1)

    return FeatureSet(numeric, categorical, list(num.columns), list(cats.columns), cards, vocab)


def entry_table(df: pd.DataFrame, line_scores: np.ndarray) -> pd.DataFrame:
    """Aggregate line scores to journal entries: an entry is as suspicious as its
    most suspicious line (max), label and marking are constant within an entry."""
    t = pd.DataFrame({
        "posting_id": df["posting_id"].values,
        "score": line_scores,
        "label": df["label"].values,
        "marking": df["marking"].values,
        "position": df["position"].values,
    })
    g = t.groupby("posting_id", sort=False).agg(
        score=("score", "max"), label=("label", "max"), marking=("marking", "max"), position=("position", "min")
    )
    return g.reset_index()
