"""Item 18: parameters and multiply-adds per 20 ms step, per decoder, next to CPU latency
(descriptive; Willa, 2026-11-10). No training: every model is cached; Wiener and Kalman are refit
at Experiment A settings (deterministic).

Definitions (fixed before running):
  - MACs: multiply-adds inside matrix products for ONE online step (one new 20 ms bin), as the
    decoder is implemented. FLOPs ~ 2 x MACs. Excluded and stated: elementwise work (z-scoring,
    biases, nonlinearities, layer norms, softmax, the causal mask).
  - Parameters: weights used at inference. Normalization constants (input/output z-scoring) are
    reported separately.
Analytic formulas (N units, H GRU hidden, d transformer width, L window, F feed-forward width,
n_lags Wiener lags, s Kalman state size):
  GRU (1 layer):       params 3H(N+H) + 6H + 2H + 2;      MACs 3H(N+H) + 2H
  Transformer:         params N d + d + L d + layers (4d^2 + 4d + 2dF + F + d + 4d) + 2d + 2d + 2
                       MACs (window recomputed per step, as implemented):
                            L N d + layers (4 L d^2 + 2 L d F + 2 L^2 d) + 2 L d
                       (streaming with a KV cache, NOT implemented, analytic only:
                            N d + layers (4 d^2 + 2 d F + 2 L d) + 2 d)
  Wiener:              params 2 n_lags N + 2;             MACs 2 n_lags N
  Kalman (steady state): params s^2 + s N + s (M, K, state mean); MACs s^2 + s N
Counted: the same quantities from the loaded models (torch: sum of parameter sizes, and
torch.utils.flop_counter over the decoder's own predict on 200 bins with the MHA fast path off,
whose output is checked equal to the fast path; numpy: a counting array substituted for W, or K
and M, through the decoder's own predict). Every analytic value must equal the counted one
(stop otherwise).
Latency: each decoder's own step_latency_us (single-threaded, batch of one), deep seeds 1-5,
median of 3 repeats per model; CPU model, core count, library versions and thread settings are
recorded. The committed latency rows (results.csv, "baselines", commit aa024b3, no CPU recorded)
are listed next to them.

Usage:  python experiments/params_macs.py     # results/params_macs.csv, results/params_macs.json
"""
import os
for var in ["OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[var] = "1"
import json
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

import channel_loss_random as h1
import channel_loss_retrain as R
import dropout_sweep as S
from common import ROOT, start_run

OUT_CSV = ROOT / "results" / "params_macs.csv"
OUT_JSON = ROOT / "results" / "params_macs.json"
N_BINS = 200
SEEDS = [1, 2, 3, 4, 5]
REPEATS = 3


# ---------------------------------------------------------------- analytic

def gru_analytic(N, H):
    return {"params": 3 * H * (N + H) + 6 * H + 2 * H + 2, "macs": 3 * H * (N + H) + 2 * H}


def transformer_analytic(N, d, layers, L, F):
    per_layer_params = 4 * d * d + 4 * d + 2 * d * F + F + d + 4 * d
    params = N * d + d + L * d + layers * per_layer_params + 2 * d + 2 * d + 2
    macs = L * N * d + layers * (4 * L * d * d + 2 * L * d * F + 2 * L * L * d) + 2 * L * d
    kv = N * d + layers * (4 * d * d + 2 * d * F + 2 * L * d) + 2 * d
    return {"params": params, "macs": macs, "macs_kv_cache_analytic": kv}


def wiener_analytic(N, n_lags):
    return {"params": 2 * n_lags * N + 2, "macs": 2 * n_lags * N}


def kalman_analytic(N, s):
    return {"params": s * s + s * N + s, "macs": s * s + s * N}


# ---------------------------------------------------------------- counted

class Counting(np.ndarray):
    """An array that counts the multiply-adds of every matmul it takes part in."""
    macs = [0]

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        args = [np.asarray(x) if isinstance(x, Counting) else x for x in inputs]
        out = getattr(ufunc, method)(*args, **kwargs)
        if ufunc is np.matmul and method == "__call__":
            Counting.macs[0] += int(np.prod(np.shape(out))) * np.shape(args[0])[-1]
        return out


def count_numpy(model, X, names):
    saved = {n: getattr(model, n) for n in names}
    for n in names:
        setattr(model, n, np.asarray(saved[n]).view(Counting))
    Counting.macs[0] = 0
    try:
        model.predict(X[:N_BINS])
    finally:
        for n, v in saved.items():
            setattr(model, n, v)
    return Counting.macs[0] / N_BINS


def count_torch(model, X):
    with torch.no_grad():
        fast = model.predict(X[1000:1000 + N_BINS])
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with FlopCounterMode(display=False) as fc:
            slow = model.predict(X[1000:1000 + N_BINS])
    finally:
        torch.backends.mha.set_fastpath_enabled(True)
    if not np.allclose(fast, slow, atol=1e-4):
        raise SystemExit("counting path differs from the production path")
    return fc.get_total_flops() / 2 / N_BINS, {str(k): v for k, v in fc.get_flop_counts()["Global"].items()}


def torch_params(model):
    return sum(p.numel() for p in model.net.parameters())


# ---------------------------------------------------------------- main

def machine():
    def sh(*c):
        try:
            return subprocess.run(c, capture_output=True, text=True).stdout.strip()
        except Exception:
            return ""
    return {"cpu": sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
            "cores": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__, "torch_threads_during_latency": 1,
            "blas_thread_env": {k: os.environ[k] for k in ["OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]}}


def latency(model, X, repeats=REPEATS):
    return [model.step_latency_us(X) for _ in range(repeats)]


def main():
    start_run([OUT_CSV, OUT_JSON])
    from data import get_session, list_sessions
    session = get_session(list_sessions().path[0])
    d = R.setup(session)
    old = pd.read_csv(ROOT / "results.csv")
    old = old[(old.experiment == "baselines") & old.latency_us.notna()].groupby("decoder").latency_us.median()
    rows = []
    for variant in [S.ALL, S.RULE13]:
        X = d["X"][variant]
        N = X.shape[1]
        deep = (["GRU", "GRU+dropout0.25", "GRU+dropout", "GRU+dropout0.75", "GRU+dropout0.9", S.AUGMENTED]
                + (["Transformer", "Transformer+dropout"] if variant == S.ALL else []))
        for label in ["Wiener", "Kalman"] + deep:
            if label in ("Wiener", "Kalman"):
                setting = dict(h1.CONFIG[label])
                setting.pop("state", None)
                models = {0: R.make_linear(label, setting, X, d, session)}
            elif label in ("Transformer", "Transformer+dropout"):
                models = {s: R.all_unit_deep(label, s, d, session, variant) for s in SEEDS}
            else:
                models = {s: S.get_model(label, s, d, session, variant)[0] for s in SEEDS}
            m = next(iter(models.values()))
            if label == "Wiener":
                a = wiener_analytic(N, m.n_lags)
                counted_params, counted_macs, ops = m.W.size + m.y_mean.size, count_numpy(m, X, ["W"]), {}
                norm = m.scaler.mu.size + m.scaler.sd.size
                shape = f"n_lags {m.n_lags}"
            elif label == "Kalman":
                s_dim = m.M.shape[0]
                a = kalman_analytic(N, s_dim)
                counted_params, counted_macs, ops = m.M.size + m.K.size + m.s_mean.size, count_numpy(m, X, ["K", "M"]), {}
                norm = m.scaler.mu.size + m.scaler.sd.size
                shape = f"state {m.state} ({s_dim}); fitted A, H, Q, R ({m.A.size + m.H.size + m.Q.size + m.R.size} values) are not needed online"
            elif label.startswith("Transformer"):
                a = transformer_analytic(N, m.d_model, m.n_layers, m.window, 2 * m.d_model)
                counted_params = torch_params(m)
                counted_macs, ops = count_torch(m, X)
                norm = m.x_mu.size + m.x_sd.size + m.y_mu.size + m.y_sd.size
                shape = f"d_model {m.d_model}, {m.n_layers} layers, {m.n_heads} heads, window {m.window}, FF {2 * m.d_model}"
            else:
                a = gru_analytic(N, m.hidden)
                counted_params = torch_params(m)
                counted_macs, ops = count_torch(m, X)
                norm = m.x_mu.size + m.x_sd.size + m.y_mu.size + m.y_sd.size
                shape = f"hidden {m.hidden}, {m.n_layers} layer"
            # Every seed has the same shape: count each seed's parameters too.
            for s, mm in models.items():
                p = torch_params(mm) if hasattr(mm, "net") else counted_params
                if p != a["params"]:
                    raise SystemExit(f"MISMATCH params {variant} {label} seed {s}: counted {p} vs analytic {a['params']}")
            if counted_macs != a["macs"]:
                raise SystemExit(f"MISMATCH MACs {variant} {label}: counted {counted_macs} vs analytic {a['macs']}")
            lat = [x for mm in models.values() for x in latency(mm, X)]
            rows.append({"variant": variant, "decoder": label, "n_units": N, "architecture": shape,
                         "params": a["params"], "params_counted": counted_params, "normalization_constants": norm,
                         "macs_per_step": a["macs"], "macs_counted": counted_macs, "flops_per_step_approx": 2 * a["macs"],
                         "macs_kv_cache_analytic": a.get("macs_kv_cache_analytic"),
                         "counted_ops": json.dumps(ops), "n_models_timed": len(models),
                         "latency_us_median": float(np.median(lat)), "latency_us_min": float(np.min(lat)),
                         "latency_us_max": float(np.max(lat)),
                         "latency_us_committed_aa024b3": float(old.get(label)) if variant == S.ALL and label in old else None})
            print(f"  {variant[:7]} {label:20s} params {a['params']:>9,d}  MACs/step {a['macs']:>10,d}  "
                  f"latency {np.median(lat):7.1f} us", flush=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    OUT_JSON.write_text(json.dumps({"machine": machine(), "n_bins_counted": N_BINS, "repeats": REPEATS,
                                    "definitions": __doc__.split("Usage:")[0].strip()}, indent=2) + "\n")
    print(f"all analytic counts equal the counted ones; saved {OUT_CSV.name}, {OUT_JSON.name}")


if __name__ == "__main__":
    main()
