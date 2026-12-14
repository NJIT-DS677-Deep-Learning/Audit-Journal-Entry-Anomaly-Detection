"""Rule based journal entry test: the baseline that stands in for "the current system".

Four classic JET rules, as defined for this ledger by its generator:
  J1  top_n      one of the 1,000 highest amount postings of a fiscal year
  J2  high_cash  cash posting above EUR 1,500
  J3  promptly   delayed or very delayed entry (entered 10+ days after posting date)
  J4  weekend | nwh   posted on a weekend or outside working hours

An exception list from rules has no natural order, so two rankings are provided
and the claim is tested against the stronger one (giving the baseline a fair chance):
  rules_count    number of rules an entry trips, ties in file order
  rules_amount   number of rules tripped, ties broken by the largest absolute amount
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rule_flags(df: pd.DataFrame) -> pd.DataFrame:
    def flag(col):
        return df[col].fillna(0).astype(float) > 0 if col in df else pd.Series(False, index=df.index)

    f = pd.DataFrame(index=df.index)
    f["J1_top_n"] = flag("top_n")
    f["J2_high_cash"] = flag("high_cash")
    if "promptly" in df:
        p = df["promptly"]
        if pd.api.types.is_numeric_dtype(p):
            prompt_value = p.mode().iloc[0]          # the most common class is "prompt"
            f["J3_delayed"] = p.fillna(prompt_value) != prompt_value
        else:
            f["J3_delayed"] = ~p.astype(str).str.lower().str.startswith("prompt")
    else:
        lag = (df["entered_date"].dt.normalize() - df["posting_date"]).dt.days
        f["J3_delayed"] = lag >= 10
    f["J4_weekend_nwh"] = flag("weekend") | flag("nwh")
    return f.astype(bool)


def rule_line_scores(df: pd.DataFrame, variant: str = "rules_amount") -> np.ndarray:
    """Line score whose entry max reproduces the rule ranking.
    Rules are counted per entry (a rule tripped by any line counts once)."""
    flags = rule_flags(df)
    per_entry = flags.groupby(df["posting_id"]).transform("max").sum(axis=1).to_numpy(dtype=float)
    if variant == "rules_count":
        return per_entry
    if variant == "rules_amount":
        max_amt = df["amount"].abs().groupby(df["posting_id"]).transform("max").to_numpy(dtype=float)
        # rule count dominates; amount only orders entries with the same count
        return per_entry * 1e3 + np.log1p(max_amt) / np.log1p(max_amt.max() + 1.0)
    raise ValueError(variant)
