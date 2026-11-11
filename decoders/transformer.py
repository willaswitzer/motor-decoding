"""Small causal transformer decoder: attends over the last `window` bins to decode velocity.

Same inputs, training loop, early stopping and unit dropout as the GRU (it subclasses
GRUDecoder and only swaps the network, prediction and latency code).

  - Each bin's population vector is projected to d_model and gets a learned position
    embedding (position within the window).
  - Attention is causal: a token sees itself and earlier bins only.
  - Training: random chunks of `window` bins; loss on every position after `burn_in`, so a
    position at index i is trained with i+1 bins of context.
  - Prediction for bin t: run the window ending at t and read the last token. So every
    prediction uses exactly `window` bins (1 s by default) of history, and an online
    version recomputes one window per new bin.
"""
import time

import numpy as np
import torch
from torch import nn

from .rnn import GRUDecoder


class _TNet(nn.Module):
    def __init__(self, n_in, d_model, n_layers, n_heads, window, dropout):
        super().__init__()
        self.inp = nn.Linear(n_in, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 2)
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(window),
                             persistent=False)

    def forward(self, x, h=None):
        """
        x [B, L, N]: B windows of L <= window bins, N z-scored units. Returns (velocity
        [B, L, 2] in z-scored units, None). The causal mask lets position i attend only to
        positions <= i, so every output is causal within the window (fit puts the loss on
        every position after burn-in; predict reads the last one).
        """
        L = x.shape[1]
        # Position embeddings are anchored at the END of the window: the last input bin
        # (the bin being decoded) always gets the last embedding. In practice L == window,
        # because fit uses chunks of `window` bins and predict zero-pads windows at the
        # session start.
        z = self.inp(x) + self.pos[:, -L:]
        z = self.enc(z, mask=self.mask[:L, :L], is_causal=True)
        return self.out(self.norm(z)), None


class TransformerDecoder(GRUDecoder):
    name = "Transformer"

    def __init__(self, d_model=128, n_layers=2, n_heads=4, window=50, dropout=0.1,
                 lr=1e-3, weight_decay=1e-2, burn_in=10, batch=32, max_epochs=100,
                 patience=8, unit_dropout=0.0, seed=0, verbose=False):
        super().__init__(hidden=d_model, n_layers=n_layers, dropout=dropout, lr=lr,
                         weight_decay=weight_decay, chunk=window, burn_in=burn_in,
                         batch=batch, max_epochs=max_epochs, patience=patience,
                         unit_dropout=unit_dropout, seed=seed, verbose=verbose)
        self.d_model, self.n_heads, self.window = d_model, n_heads, window

    def params(self):
        return {"d_model": self.d_model, "n_layers": self.n_layers, "n_heads": self.n_heads,
                "window": self.window, "dropout": self.dropout, "lr": self.lr,
                "weight_decay": self.weight_decay, "unit_dropout": self.unit_dropout}

    def _build_net(self, n_in):
        return _TNet(n_in, self.d_model, self.n_layers, self.n_heads, self.window, self.dropout)

    @torch.no_grad()
    def predict(self, X, rows=None, block=2000):
        """Velocity at each requested bin from the `window` bins ending there (zero-padded
        before the session starts, i.e. the training mean)."""
        self.net.eval()
        W = self.window
        Xz = ((X - self.x_mu) / self.x_sd).astype(np.float32)
        Xp = torch.from_numpy(np.concatenate([np.zeros((W - 1, X.shape[1]), np.float32), Xz]))
        if rows is None:
            idx = np.arange(len(X))
        elif rows.dtype == bool:
            idx = np.flatnonzero(rows)
        else:
            idx = np.asarray(rows)
        offs = torch.arange(W)
        out = []
        for s in range(0, len(idx), block):
            b = torch.from_numpy(idx[s:s + block]).long()[:, None] + offs   # padded coords
            p, _ = self.net(Xp[b])
            out.append(p[:, -1])
        pred = torch.cat(out).numpy() * self.y_sd + self.y_mu
        return pred.astype(np.float32)

    @torch.no_grad()
    def step_latency_us(self, X, n=500):
        """Mean time for one online step (shift the window, run it, read the last token),
        single-threaded CPU, batch of one."""
        self.net.eval()
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        Xz = torch.from_numpy(((X[:n] - self.x_mu) / self.x_sd).astype(np.float32))
        buf = torch.zeros(1, self.window, X.shape[1])
        t0 = time.perf_counter()
        for t in range(n):
            buf = torch.roll(buf, -1, dims=1)
            buf[0, -1] = Xz[t % len(Xz)]
            _ = self.net(buf)[0][0, -1]
        dt = 1e6 * (time.perf_counter() - t0) / n
        torch.set_num_threads(threads)
        return dt
