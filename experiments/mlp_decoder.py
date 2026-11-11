"""The item 10 MLP decoder (spec docs/specs/mlp-control-v1.md), in its own module.

It lives here, not in the script that trains it (experiments/mlp_control.py), so that pickled models
record the class as `mlp_decoder.MLPDecoder` and load from any entry point. The first 15 models were
pickled from the script as `__main__.MLPDecoder` and could not be loaded (audit 2026-11-11, H1).

The cache key's source fingerprint (`params()["source_sha"]`) is the hash of this file only, so edits
to the scoring script do not change any MLP's cache key.
"""
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from decoders import lagged

HERE = Path(__file__).resolve()
N_LAGS = 40


def source_sha():
    return hashlib.sha256(HERE.read_bytes()).hexdigest()[:12]


def _r2(y, p):
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    return float(np.mean(1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)))


def row_indices(rows, n):
    """Row indices from None (every row), a boolean mask, or an index array."""
    if rows is None:
        return np.arange(n)
    rows = np.asarray(rows)
    if rows.dtype == bool:
        return np.flatnonzero(rows)
    return rows


class MLPDecoder:
    name = "MLP"

    def __init__(self, hidden=128, n_lags=N_LAGS, dropout=0.2, lr=1e-3, weight_decay=1e-4, batch=256,
                 max_epochs=100, patience=8, seed=0):
        self.hidden, self.n_lags, self.dropout = hidden, n_lags, dropout
        self.lr, self.weight_decay, self.batch = lr, weight_decay, batch
        self.max_epochs, self.patience, self.seed = max_epochs, patience, seed
        self.chunk, self.burn_in = 0, 0                     # read by model_cache.cache_config

    def params(self):
        return {"hidden": self.hidden, "n_lags": self.n_lags, "dropout": self.dropout, "lr": self.lr,
                "weight_decay": self.weight_decay, "layers": 2, "source_sha": source_sha()}

    def stack(self, X, rows):
        return lagged(X, self.n_lags, rows)

    def standardization(self, X, rows, block=5000):
        """Mean and SD of each lagged column over `rows` (computed in blocks; float32 like Wiener's)."""
        s1 = s2 = 0.0
        for i in range(0, len(rows), block):
            Z = self.stack(X, rows[i:i + block]).astype(np.float64)
            s1 = s1 + Z.sum(0)
            s2 = s2 + (Z ** 2).sum(0)
        mu = s1 / len(rows)
        sd = np.sqrt(np.maximum(s2 / len(rows) - mu ** 2, 0.0))
        return mu.astype(np.float32), (sd + 1e-6).astype(np.float32)

    def fit(self, X, y, train, val):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        train_rows, val_rows = np.flatnonzero(train), np.flatnonzero(val)
        self.mu, self.sd = self.standardization(X, train_rows)   # training rows only
        Zval = torch.from_numpy((self.stack(X, val_rows) - self.mu) / self.sd)
        self.y_mu, self.y_sd = y[train].mean(0), y[train].std(0) + 1e-6
        D = X.shape[1] * self.n_lags
        self.net = nn.Sequential(nn.Linear(D, self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
                                 nn.Linear(self.hidden, self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
                                 nn.Linear(self.hidden, 2))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        yz = torch.from_numpy(((y - self.y_mu) / self.y_sd).astype(np.float32))
        best, best_state, bad, self.history = -np.inf, None, 0, []
        for epoch in range(self.max_epochs):
            self.net.train()
            order = rng.permutation(train_rows)
            for b in range(0, len(order), self.batch):
                rows = order[b:b + self.batch]
                xb = torch.from_numpy((self.stack(X, rows) - self.mu) / self.sd)
                loss = ((self.net(xb) - yz[rows]) ** 2).sum(1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                pv = self.net(Zval).numpy() * self.y_sd + self.y_mu
            r2 = _r2(y[val_rows], pv)
            self.history.append(r2)
            if r2 > best + 1e-4:
                best, best_state, bad = r2, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.val_r2, self.epochs_run = best, epoch + 1
        return self

    @torch.no_grad()
    def predict(self, X, rows=None, block=4000):
        self.net.eval()
        idx = row_indices(rows, len(X))
        out = []
        for s in range(0, len(idx), block):
            z = torch.from_numpy((self.stack(X, idx[s:s + block]) - self.mu) / self.sd)
            out.append(self.net(z).numpy())
        return (np.concatenate(out) * self.y_sd + self.y_mu).astype(np.float32)
