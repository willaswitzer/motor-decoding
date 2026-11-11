"""Item 10: MLP control (descriptive; reading fixed in advance). Frozen spec: docs/specs/mlp-control-v1.md.

A feedforward network on exactly Wiener's input (40 causal lags x units, each lagged column z-scored
on training rows), width chosen on validation with seed 0 (rules 9, 10), seeds 1-5 at that width, all
units and rule 13 (92 units). Scored like Experiment A against the GRU and Wiener. Reading: "≈" = the
paired 95% trial CI includes 0; MLP ≈ GRU (and above Wiener) -> mostly nonlinearity; MLP ≈ Wiener
(and below GRU) -> mostly recurrence; clearly between -> both; ≈ both -> unresolved.

Usage:
  python experiments/mlp_control.py --train-only   # width selection + seeds (writes the selection file)
  python experiments/mlp_control.py                # score (every model must be cached)
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import bootstrap
import channel_loss_random as h1
import channel_loss_retrain as R
import model_cache
import uncertainty_bootstrap as ub
from common import ROOT, start_run
from decoders import lagged

HERE = Path(__file__).resolve()
N_LAGS = 40
GRID = [64, 128, 256, 512]
RULE10_GAIN = 0.01
SEEDS = [1, 2, 3, 4, 5]
ALL, RULE13 = "all units", R.RULE13
SELECTION_JSON = ROOT / "results" / "mlp_control_selection.json"
OUT_CSV = ROOT / "results" / "mlp_control.csv"
FIGURE = ROOT / "figures" / "mlp_control.png"


def source_sha():
    return hashlib.sha256(HERE.read_bytes()).hexdigest()[:12]


def _r2(y, p):
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    return float(np.mean(1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)))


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
        idx = np.arange(len(X)) if rows is None else (np.flatnonzero(rows) if np.asarray(rows).dtype == bool else rows)
        out = []
        for s in range(0, len(idx), block):
            z = torch.from_numpy((self.stack(X, idx[s:s + block]) - self.mu) / self.sd)
            out.append(self.net(z).numpy())
        return (np.concatenate(out) * self.y_sd + self.y_mu).astype(np.float32)


def reading(d_gru, d_wiener):
    """d_gru = (point, lo, hi) of MLP − GRU; d_wiener of MLP − Wiener. The fixed reading."""
    approx_g = d_gru[1] <= 0 <= d_gru[2]
    approx_w = d_wiener[1] <= 0 <= d_wiener[2]
    above_w, below_g = d_wiener[1] > 0, d_gru[2] < 0
    if approx_g and approx_w:
        return "unresolved"
    if approx_g and above_w:
        return "mostly nonlinearity"
    if approx_w and below_g:
        return "mostly recurrence"
    if above_w and below_g:
        return "both contribute"
    return "outside the four readings: " + ("MLP above GRU" if d_gru[1] > 0 else "MLP below Wiener")


# ---------------------------------------------------------------- models and requests

def unit_set(d, variant):
    spec = {"kind": "all units", "experiment": "mlp_control"}
    if variant == RULE13:
        spec.update({"deduplicated": True, "dropped_hash": model_cache.index_hash(np.array(d["drop"]))})
    return spec


def request(hidden, seed, d, session, variant):
    return model_cache.cache_config(MLPDecoder(hidden=hidden, seed=seed), {**h1.INPUT_SPEC, "unit_set": unit_set(d, variant)},
                                    h1.target_spec(session), session["session"].split("_")[1], d["pools"][variant],
                                    d["train"], d["val"])


def get_mlp(hidden, seed, d, session, variant, allow_train=False):
    config = request(hidden, seed, d, session, variant)
    fit = (lambda: MLPDecoder(hidden=hidden, seed=seed).fit(d["X"][variant], d["y"], d["train"], d["val"])) \
        if allow_train else R.must_not_train
    return model_cache.get_or_train("MLP", config, fit, h1.MODELS)


def requests(d, session, selection):
    out = {(ALL, h, 0): request(h, 0, d, session, ALL) for h in selection["scored"]}
    for variant in [ALL, RULE13]:
        for s in SEEDS:
            out[(variant, selection["hidden"], s)] = request(selection["hidden"], s, d, session, variant)
    return out


def select_width(d, session):
    scores = {}

    def score(h):
        if h not in scores:
            m, _, trained = get_mlp(h, 0, d, session, ALL, allow_train=True)
            scores[h] = float(m.val_r2)
            print(f"  width {h} seed 0: val R² {scores[h]:.4f} ({'trained' if trained else 'cached'})", flush=True)
        return scores[h]
    for h in GRID:
        score(h)
    best = max(GRID, key=lambda h: (scores[h], -h))
    for up in (True, False):
        while best == (max(scores) if up else min(scores)):
            nxt = best * 2 if up else best // 2
            if nxt < 8 or score(nxt) < scores[best] + RULE10_GAIN:
                break
            best = nxt
    return best, scores


# ---------------------------------------------------------------- scoring

def score(session, d, selection):
    velocity = d["y"]
    test = d["test"]
    trials = ub.TestTrials(session, test)
    speed = np.linalg.norm(velocity, axis=1)
    subsets = {"all": trials.bins(np.ones(len(velocity), bool)), "moving_above_10cms": trials.bins(speed > 10.0)}
    counts = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)
    retrain = pd.read_csv(R.DRAWS_CSV)
    rows = []
    for variant in [ALL, RULE13]:
        X = d["X"][variant]
        h = selection["hidden"]
        preds = {"MLP": [get_mlp(h, s, d, session, variant)[0].predict(X) for s in SEEDS]}
        setting = dict(h1.CONFIG["Wiener"])
        preds["Wiener"] = [R.make_linear("Wiener", setting, X, d, session).predict(X)]
        preds["GRU"] = [R.all_unit_deep("GRU", s, d, session, variant).predict(X) for s in SEEDS]
        for label in ["Wiener", "GRU"]:
            seeds = [0] if label == "Wiener" else SEEDS
            for s, p in zip(seeds, preds[label]):
                got = ub.pooled_r2(velocity, p, subsets["all"])
                if variant == ALL:
                    ub.check(f"{label} seed {s}", got, ub.committed_r2(ROOT / "results.csv", experiment="baselines",
                                                                       decoder=label, condition="clean", seed=s),
                             ub.REPRODUCE_TOL)
                else:
                    ref = retrain[(retrain.variant == RULE13) & (retrain.decoder == label) & (retrain.seed == s)
                                  & (retrain.condition == "silenced zeroed")].clean_r2.unique()
                    ub.check(f"rule 13 {label} seed {s}", got, float(ref[0]), 2e-4)
        for subset, bins in subsets.items():
            st = {k: [ub.stats(velocity, p, bins) for p in v] for k, v in preds.items()}
            for k in ["MLP", "GRU", "Wiener"]:
                point, (lo, hi) = bootstrap.interval(st[k], counts)
                rows.append({"variant": variant, "subset": subset, "quantity": f"R² {k}", "point": point,
                             "ci_low": lo, "ci_high": hi})
            diffs = {}
            for other in ["Wiener", "GRU"]:
                point, (lo, hi) = bootstrap.paired_difference(st["MLP"], st[other], counts)
                diffs[other] = (point, lo, hi)
                rows.append({"variant": variant, "subset": subset, "quantity": f"MLP − {other}", "point": point,
                             "ci_low": lo, "ci_high": hi})
            m = bootstrap.seed_mean_r2(st["MLP"], counts)
            g = bootstrap.seed_mean_r2(st["GRU"], counts)
            w = bootstrap.seed_mean_r2(st["Wiener"], counts)
            once = np.ones((1, counts.shape[1]))
            share_pt = float(((bootstrap.seed_mean_r2(st["MLP"], once) - bootstrap.seed_mean_r2(st["Wiener"], once))
                              / (bootstrap.seed_mean_r2(st["GRU"], once) - bootstrap.seed_mean_r2(st["Wiener"], once)))[0])
            lo, hi = bootstrap.percentile_ci((m - w) / (g - w))
            rows.append({"variant": variant, "subset": subset, "quantity": "share of GRU − Wiener recovered by MLP",
                         "point": share_pt, "ci_low": lo, "ci_high": hi})
            rows.append({"variant": variant, "subset": subset, "quantity": "reading",
                         "point": None, "ci_low": None, "ci_high": None,
                         "note": reading(diffs["GRU"], diffs["Wiener"])})
    N = d["X"][ALL].shape[1]
    D = N * N_LAGS
    h = selection["hidden"]
    rows.append({"variant": ALL, "subset": "", "quantity": "MLP params / MACs per step",
                 "point": D * h + h + h * h + h + 2 * h + 2, "ci_low": None, "ci_high": None,
                 "note": f"MACs per step {D * h + h * h + 2 * h} (GRU 273,920)"})
    return pd.DataFrame(rows)


def figure(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figure_style as style
    style.apply()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    g = df[(df.subset == "all") & df.quantity.str.startswith("R² ")]
    for i, variant in enumerate([ALL, RULE13]):
        v = g[g.variant == variant].set_index("quantity").reindex(["R² Wiener", "R² MLP", "R² GRU"])
        x = np.arange(3) + (i - 0.5) * 0.25
        ax.errorbar(x, v.point, yerr=[v.point - v.ci_low, v.ci_high - v.point], fmt="o",
                    label=variant, color=["#2a78d6", "#8a8984"][i])
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Wiener (linear, 40 lags)", "MLP (nonlinear, 40 lags)", "GRU (recurrent)"], fontsize=8)
    ax.set_ylabel("test R² (28 trials)")
    ax.set_title("MLP control: nonlinearity vs recurrence")
    ax.legend(fontsize=7)
    fig.savefig(FIGURE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    from data import get_session, list_sessions
    session = get_session(list_sessions().path[0])
    d = R.setup(session)
    if args.train_only:
        start_run([SELECTION_JSON])
        hidden, scores = select_width(d, session)
        selection = {"hidden": hidden, "scored": sorted(scores), "val_r2": {str(k): v for k, v in sorted(scores.items())}}
        SELECTION_JSON.write_text(json.dumps(selection, indent=2) + "\n")
        print(f"selected width {hidden}", flush=True)
        for variant in [ALL, RULE13]:
            for s in SEEDS:
                t0 = time.time()
                _, _, trained = get_mlp(hidden, s, d, session, variant, allow_train=True)
                print(f"  {variant[:7]} seed {s}: {'trained' if trained else 'cached'} ({time.time() - t0:.0f} s)", flush=True)
        return
    start_run([OUT_CSV, FIGURE])
    selection = json.loads(SELECTION_JSON.read_text())
    df = score(session, d, selection)
    df.to_csv(OUT_CSV, index=False)
    figure(df)
    print(df.to_string())


if __name__ == "__main__":
    main()
