"""Corruption-augmented training for the GRU (item 12; spec docs/specs/dropout-sweep-v1.md).

AugmentedGRUDecoder trains like GRUDecoder with channel dropout, except that each affected unit
gets one corruption drawn from a mix (zeroing, Gaussian and Poisson noise, gain, stuck high,
drift; cross-talk is held out), applied as item 17 applies it: to the raw 20 ms counts of the
chunk plus its kernel history, clipped at 0, smoothed with the same causal kernel, z-scored with
the clean training statistics. decoders/ is unchanged: `fit` is a copy of GRUDecoder.fit with
only the silence_units step replaced, so cached models keep their source fingerprint.

The per-chunk rate and the affected-unit mask are drawn with exactly the torch calls that
silence_units makes, so with types=("zeroing",) this is channel dropout at max_rate, bit for bit,
and with max_rate=0 it is the plain GRU (tests/test_corruption_training.py).
"""
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

import channel_corruption as C
import channel_loss_random as h1
from decoders import causal_gaussian_smooth
from decoders.rnn import GRUDecoder, chunk_loss, chunk_starts, _r2

HERE = Path(__file__).resolve().parent
TYPES = ("zeroing", "gaussian", "poisson", "gain", "stuck high", "drift")      # cross-talk held out
LEVELS = {"zeroing": [None], **{kind: levels for kind, levels in C.TYPES}}
RNG_TAG = 1212
KERNEL_HISTORY = int(np.ceil(4 * h1.SMOOTH_SD_BINS))                            # 10 bins


def source_sha():
    digest = hashlib.sha256()
    for name in ["corruption_training.py", "channel_corruption.py"]:
        digest.update(name.encode())
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()[:12]


def sample_mask(n_chunks, n_units, max_rate):
    """The rate and affected-unit mask, drawn exactly as decoders.rnn.silence_units draws them."""
    rate = torch.rand(n_chunks, 1, 1) * max_rate
    return torch.rand(n_chunks, 1, n_units) < rate                     # [B, 1, N]


def corrupt_chunk(window_counts, units, kinds, levels, sigma, q99, rng, n_pad=0):
    """window_counts [L + chunk, N] raw counts (kernel history then the chunk). units: affected
    column indices; kinds/levels: one per unit (no zeroing here). Returns the smoothed corrupted
    input of those units over the chunk's bins [chunk, len(units)]. n_pad: leading rows that are
    padding before the session start; they stay zero (no corruption before the recording)."""
    n_hist = KERNEL_HISTORY
    out = window_counts.astype(np.float64)
    drift_window = (n_hist, len(out) - 1)
    for kind in dict.fromkeys(kinds):
        for level in dict.fromkeys(lv for k, lv in zip(kinds, levels) if k == kind):
            cols = np.array([u for u, k, lv in zip(units, kinds, levels) if k == kind and lv == level])
            out, _ = C.corrupt_counts(out, cols, kind, level, sigma, q99, rng, drift_window)
    out[:n_pad] = 0.0
    return causal_gaussian_smooth(out[:, units], h1.SMOOTH_SD_BINS)[n_hist:]


class AugmentedGRUDecoder(GRUDecoder):
    name = "GRU"

    def __init__(self, max_rate=0.5, types=TYPES, **kwargs):
        super().__init__(**kwargs)
        self.max_rate, self.types = max_rate, tuple(types)

    def params(self):
        p = super().params()
        p["train_corruption"] = {"max_rate": self.max_rate, "types": list(self.types),
                                 "levels": {k: LEVELS[k] for k in self.types}, "rng_tag": RNG_TAG,
                                 "source_sha": source_sha()}
        return p

    def augment(self, xb, idx, counts_pad, zero_z, sigma, q99, rng):
        """xb [B, T, N] z-scored clean batch; idx [B, T] bin indices. Returns the augmented batch."""
        dead = sample_mask(xb.shape[0], xb.shape[2], self.max_rate)
        out = xb.clone()
        for b in range(xb.shape[0]):
            units = np.flatnonzero(dead[b, 0].numpy())
            if len(units) == 0:
                continue
            kinds = [self.types[i] for i in rng.integers(0, len(self.types), size=len(units))]
            levels = [LEVELS[k][rng.integers(0, len(LEVELS[k]))] for k in kinds]
            zero = np.array([k == "zeroing" for k in kinds])
            if zero.any():
                z_units = torch.from_numpy(units[zero])
                out[b][:, z_units] = zero_z[z_units]
            if (~zero).any():
                rest = units[~zero]
                start = int(idx[b, 0])
                window = counts_pad[start:start + KERNEL_HISTORY + xb.shape[1]]   # padded: history then chunk
                smoothed = corrupt_chunk(window, rest, [k for k, z in zip(kinds, zero) if not z],
                                         [lv for lv, z in zip(levels, zero) if not z], sigma, q99, rng,
                                         n_pad=max(0, KERNEL_HISTORY - start))
                z = (smoothed - self.x_mu[rest]) / self.x_sd[rest]
                out[b][:, torch.from_numpy(rest)] = torch.from_numpy(z.astype(np.float32))
        return out

    # A copy of GRUDecoder.fit; the only change is the augmentation step (marked).
    def fit(self, X, y, train, val, excluded=None, counts=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.x_mu, self.x_sd = X[train].mean(0), X[train].std(0) + 1e-6
        self.y_mu, self.y_sd = y[train].mean(0), y[train].std(0) + 1e-6
        Xz = torch.from_numpy(((X - self.x_mu) / self.x_sd).astype(np.float32))
        yz = torch.from_numpy(((y - self.y_mu) / self.y_sd).astype(np.float32))
        w = torch.from_numpy(train.astype(np.float32))

        starts = chunk_starts(train, self.chunk, self.burn_in, excluded)
        per_epoch = max(1, int(train.sum() // (self.chunk - self.burn_in)))

        N = X.shape[1]
        self.net = self._build_net(N)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        offs = torch.arange(self.chunk)
        zero_z = torch.from_numpy((-self.x_mu / self.x_sd).astype(np.float32))  # a dead unit
        # --- augmentation state (not kept on the model) ---
        if self.max_rate > 0:
            if counts is None:
                raise ValueError("corruption-augmented training needs the raw counts")
            counts_pad = np.vstack([np.zeros((KERNEL_HISTORY, N), counts.dtype), counts])
            sigma, q99 = C.unit_stats(counts, X, train)
            aug_rng = np.random.default_rng([self.seed, RNG_TAG])
        best, best_state, bad, self.history = -np.inf, None, 0, []
        for epoch in range(self.max_epochs):
            self.net.train()
            order = rng.choice(starts, size=per_epoch, replace=False if per_epoch <= len(starts) else True)
            for b in range(0, per_epoch, self.batch):
                idx = torch.from_numpy(order[b:b + self.batch]).long()[:, None] + offs
                xb, yb, wb = Xz[idx], yz[idx], w[idx].clone()
                wb[:, :self.burn_in] = 0
                if self.max_rate > 0:                                   # --- changed step ---
                    xb = self.augment(xb, idx, counts_pad, zero_z, sigma, q99, aug_rng)
                pred, _ = self.net(xb)
                loss = chunk_loss(pred, yb, wb)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()

            r2 = _r2(y[val], self.predict(X, rows=val))
            self.history.append(r2)
            if self.verbose:
                print(f"      epoch {epoch:2d}  loss {loss.item():.3f}  val R² {r2:.3f}")
            if r2 > best + 1e-4:
                best, best_state, bad = r2, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.val_r2, self.epochs_run = best, epoch + 1
        return self
