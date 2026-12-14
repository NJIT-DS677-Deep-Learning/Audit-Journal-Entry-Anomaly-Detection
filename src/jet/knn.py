"""kNN reference detector (distance to the 5th nearest neighbour), the strongest
non-deep detector at a 1,000 entry budget in the benchmark paper. Used as a reference
point, not as the claim's baseline. Categoricals are one-hot encoded."""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def knn_scores(numeric: np.ndarray, categorical: np.ndarray, cardinalities: list[int], k: int = 5,
               n_jobs: int = -1) -> np.ndarray:
    onehots = [np.eye(c, dtype=np.float32)[categorical[:, i]] for i, c in enumerate(cardinalities)]
    X = np.hstack([numeric.astype(np.float32)] + onehots)
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=n_jobs).fit(X)
    dist, _ = nn.kneighbors(X)          # column 0 is the point itself
    return dist[:, k]


def knn_paper_encoding(df, fs) -> np.ndarray:
    """Input closer to the benchmark's E_base encoding (Gronewald, Scherer, Mehdiyev 2026, Table 4):
    standardized amount and entry lag only as numeric inputs (no hour, weekday, document lag or
    line count), one-hot tax code, user and account, and contra account as log frequency plus
    one-hot of its 20 most frequent values. Used only to investigate the replication gap."""
    import pandas as pd
    amt = df["amount"].abs().to_numpy(dtype=float)
    lag = fs.numeric[:, fs.numeric_names.index("entry_lag_days")]
    num = np.column_stack([(amt - amt.mean()) / amt.std(), lag])
    blocks = [num.astype(np.float32)]
    for name in ["tax_code", "user", "gl_account"]:
        i = fs.categorical_names.index(name)
        blocks.append(np.eye(fs.cardinalities[i], dtype=np.float32)[fs.categorical[:, i]])
    ci = fs.categorical_names.index("contra_account")
    contra = pd.Series(fs.categorical[:, ci])
    freq = contra.map(contra.value_counts()).to_numpy(dtype=float)
    lf = np.log(freq); lf = (lf - lf.mean()) / (lf.std() or 1.0)
    top20 = contra.value_counts().index[:20]
    oh = np.stack([(contra == v).to_numpy(dtype=np.float32) for v in top20], axis=1)
    blocks += [lf[:, None].astype(np.float32), oh]
    return np.hstack(blocks)


def knn_from_matrix(X: np.ndarray, k: int = 5, n_jobs: int = -1) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=n_jobs).fit(X)
    dist, _ = nn.kneighbors(X)
    return dist[:, k]
