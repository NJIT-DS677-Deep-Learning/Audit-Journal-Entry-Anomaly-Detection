"""Generate a SMALL FAKE ledger with the same columns as the real dataset.

Purpose: check that the code runs end to end before the real CSV is downloaded.
Numbers produced on this file mean nothing and must never be reported.

    python tests/make_mock_ledger.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)

N_ENTRIES = 6000
accounts = ["1000", "1200", "1400", "1600", "1800", "3300", "4400", "5000", "6000", "6300", "6800", "8400"]
users = ["anna", "ben", "carla", "dave", "emre", "fay"]
start = pd.Timestamp("2022-01-01")

rows = []
for e in range(N_ENTRIES):
    pid = f"JE{e:06d}"
    post = start + pd.Timedelta(days=int(rng.integers(0, 730)))
    entered = post + pd.Timedelta(days=int(rng.choice([0, 0, 0, 1, 2])), hours=int(rng.integers(8, 17)),
                                  minutes=int(rng.integers(0, 60)))
    amt = float(np.round(rng.lognormal(6, 1.2), 2))
    debit, credit = rng.choice(accounts, 2, replace=False)
    user = rng.choice(users[:4])
    for acct, side in [(debit, "D"), (credit, "C")]:
        rows.append(dict(posting_id=pid, document_date=post - pd.Timedelta(days=int(rng.integers(0, 5))),
                         posting_date=post, entered_date=entered, gl_account=acct, gl_account_name=f"Account {acct}",
                         amount=amt, cd_flag=side, user=user, tax_rate=float(rng.choice([0.0, 0.19])),
                         ref_id=None, text="mock posting", label=0, marking=0))
df = pd.DataFrame(rows)

# inject a handful of fake anomalies of each marking so the metrics code has something to count
ent_ids = df["posting_id"].unique()
anom = rng.choice(ent_ids, 160, replace=False)
for i, pid in enumerate(anom):
    m = i % 8 + 1
    sel = df["posting_id"] == pid
    df.loc[sel, ["label", "marking"]] = [1, m]
    if m in (1, 2):
        df.loc[sel, "amount"] *= 40
    if m in (3, 4):
        df.loc[sel, "entered_date"] += pd.Timedelta(days=15 if m == 3 else 40)
    if m == 5:
        df.loc[sel, "entered_date"] = df.loc[sel, "entered_date"].dt.normalize() + pd.Timedelta(hours=23)
    if m == 6:
        df.loc[sel, "entered_date"] += pd.Timedelta(days=(5 - df.loc[sel, "entered_date"].dt.weekday.iloc[0]) % 7)
    if m == 7:
        df.loc[sel & (df["cd_flag"] == "C"), "gl_account"] = "1810"
    df.loc[sel, "user"] = rng.choice(users[4:])

lag = (df["entered_date"].dt.normalize() - df["posting_date"]).dt.days
df["promptly"] = np.select([lag >= 30, lag >= 10], [2, 1], 0)
df["weekend"] = (df["entered_date"].dt.weekday >= 5).astype(int)
df["nwh"] = ((df["entered_date"].dt.hour < 7) | (df["entered_date"].dt.hour >= 19)).astype(int)
df["top_n"] = (df["amount"].rank(ascending=False, method="first") <= 300).astype(int)
df["high_cash"] = ((df["gl_account"] == "1000") & (df["amount"] > 1500)).astype(int)

out = ROOT / "data" / "mock" / "mock_ledger_FOR_TESTING_ONLY.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"Wrote {len(df):,} fake lines to {out}")
