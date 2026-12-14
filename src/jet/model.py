"""Autoencoder with learned embeddings for categorical ledger fields (AE-emb).

Architecture follows the AE-emb detector of the benchmark paper
(Gronewald, Scherer, Mehdiyev, 2026, Table 4) so the result can be anchored:
  embeddings for each categorical field, encoder 64 -> 32 -> 8 with LeakyReLU(0.01),
  symmetric decoder, one squared-error head for the numeric block and one
  cross-entropy head per categorical field, Adam 1e-3.
On the public ledger the paper trains 30 epochs with batch 256.

Anomaly score of a posting line = its reconstruction loss. Per-field losses are kept
so every flagged entry can be explained ("the user field was hard to reconstruct").
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def default_emb_dim(cardinality: int) -> int:
    return int(max(1, min(10, math.ceil(cardinality / 2))))


class EmbeddingAutoencoder(nn.Module):
    def __init__(self, n_numeric: int, cardinalities: list[int], emb_dims: list[int] | None = None,
                 hidden=(64, 32), latent: int = 8):
        super().__init__()
        emb_dims = emb_dims or [default_emb_dim(c) for c in cardinalities]
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cardinalities, emb_dims)])
        d_in = n_numeric + sum(emb_dims)
        act = lambda: nn.LeakyReLU(0.01)
        self.encoder = nn.Sequential(nn.Linear(d_in, hidden[0]), act(), nn.Linear(hidden[0], hidden[1]), act(),
                                     nn.Linear(hidden[1], latent))
        self.decoder = nn.Sequential(act(), nn.Linear(latent, hidden[1]), act(), nn.Linear(hidden[1], hidden[0]), act())
        self.num_head = nn.Linear(hidden[0], n_numeric)
        self.cat_heads = nn.ModuleList([nn.Linear(hidden[0], c) for c in cardinalities])

    def forward(self, x_num, x_cat):
        e = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        h = self.decoder(self.encoder(torch.cat([x_num] + e, dim=1)))
        return self.num_head(h), [head(h) for head in self.cat_heads]


def per_field_losses(model, x_num, x_cat):
    """(batch, n_numeric + n_cat) matrix of per-field reconstruction losses."""
    num_out, cat_out = model(x_num, x_cat)
    num_l = (num_out - x_num) ** 2
    cat_l = torch.stack([F.cross_entropy(o, x_cat[:, i], reduction="none") for i, o in enumerate(cat_out)], dim=1)
    return torch.cat([num_l, cat_l], dim=1)


def train_and_score(numeric: np.ndarray, categorical: np.ndarray, cardinalities: list[int], *, seed: int = 0,
                    epochs: int = 30, batch_size: int = 256, lr: float = 1e-3, latent: int = 8,
                    device: str | None = None, log_every: int = 5, verbose: bool = True, train_mask=None):
    """Fit unsupervised (no labels) on all lines, or only on `train_mask` lines, then score
    every line. Returns per-line scores, per-field losses and the loss history."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    xn = torch.tensor(numeric, dtype=torch.float32)
    xc = torch.tensor(categorical, dtype=torch.long)
    model = EmbeddingAutoencoder(xn.shape[1], cardinalities, latent=latent).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_idx = torch.arange(len(xn)) if train_mask is None else torch.from_numpy(np.flatnonzero(train_mask))
    n_train = len(train_idx)
    n = len(xn)
    gen = torch.Generator().manual_seed(seed)
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = train_idx[torch.randperm(n_train, generator=gen)]
        total = 0.0
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            loss = per_field_losses(model, xn[idx].to(device), xc[idx].to(device)).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / n_train)
        if verbose and (ep == 1 or ep % log_every == 0 or ep == epochs):
            print(f"  epoch {ep:3d}/{epochs}  mean loss {history[-1]:.4f}", flush=True)

    model.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, n, 8192):
            parts.append(per_field_losses(model, xn[i:i + 8192].to(device), xc[i:i + 8192].to(device)).cpu())
    field_losses = torch.cat(parts).numpy()
    return field_losses.sum(axis=1), field_losses, history
