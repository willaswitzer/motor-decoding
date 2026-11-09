"""H6, Experiment B: is the reach target decodable from delay-period activity before the
hand moves, and does PMd carry more target information per unit than M1 during the delay?
Spec (frozen 2026-11-08): docs/specs/h6-delay-target-v2.md (replaces v1). Folds: experiments/folds.py
(item 9's blocked 5-fold CV), predictions pooled over all rewarded trials.

Per trial (day 0, bin-end labels):
  - primary window: from the first bin starting at or after target onset + 200 ms, up to
    and not including the go bin (trial_table's go_bin); secondary: from the first bin
    starting at or after target onset. A trial with an empty primary window is excluded
    and counted.
  - features: mean firing rate per unit over the window, from RAW spike counts (not the
    causal-smoothed rates, whose kernel would carry spikes from before the window start
    into it).
  - kinematic control: the same classifiers on hand velocity over the same window
    (logistic regression: mean vx, vy; GRU: the velocity sequence). Trials whose maximum
    speed in the primary window exceeds 5 cm/s are counted.

Decoders, per fold, trained on the fold's training trials:
  - multinomial logistic regression, L2; strength C chosen on the fold's validation trials
    (accuracy; ties go to the smaller C, i.e. stronger regularization), refit on the
    training trials; inputs z-scored with training-trial statistics.
  - small GRU classifier over the window's bins (per-bin counts z-scored with training
    statistics; class read from the state at the last window bin); hidden size chosen
    per fold on validation accuracy with seed 0; seeds 1-5 reported; early stopping on
    validation loss.
Folds' purge masks are not needed here: every feature is built from the trial's own
window, raw counts, so no training input contains another trial's spikes.

Part 1 (target decodable): the bar is max(12.5% chance, the majority-class rate, the
kinematic control's accuracy for the same decoder), all reported. For logistic regression
or the GRU, the lower end of the 95% trial-bootstrap CI (2,000 resamples of trials, pooled
CV predictions; GRU: seed-mean accuracy) of all-unit accuracy must exceed the bar.
Part 2 (PMd > M1 per unit at equal firing rate): item 13's v2 sets (experiments/unit_sets.py):
10 draws of 34 rate-matched (M1, PMd) pairs, the faster unit of each pair thinned to its
partner's rate (fresh recorded seed per draw; before training and testing). For draw j,
e_j = accuracy_PMd(j) - accuracy_M1(j); effect = mean over draws (and seeds); SE =
sqrt(var_draws / n_draws + var_seeds(d_s) / n_seeds), var_draws the per-seed variance of
e_j over draws (seed term 0 for logistic regression). Logistic regression must exceed
2·SE; the GRU is reported only. Unmatched (per unit as the units are; secondary, always
reported next to the verdict): 10 random 34-unit PMd draws vs all 34 M1 units, unthinned,
logistic regression.
H6 is supported only if both parts hold.
Secondary (no verdict): the full window (logistic regression), the unmatched comparison.
Frozen rule 10 (grid edges; added 2026-11-08 after the first v2 run, which had not applied
it): if a selected C or GRU hidden size is at a grid edge, the grid is extended once
(C x10 or /10; hidden size x2 or /2) and the new value is adopted only if it gains at
least RULE10_MIN_GAIN validation accuracy.
Post hoc, descriptive (Willa, 2026-11-08; does not re-decide the verdict): the kinematic
control on hand POSITION (mean px, py; GRU: the position sequence) and on position +
velocity, in the same window, reported next to Part 1.

Outputs: results/h6_delay_target.csv (one row per reported quantity),
results/h6_predictions.csv (pooled per-trial predictions), and the verdict lines.

Usage:  python experiments/delay_target.py            # full run
        python experiments/delay_target.py --quick    # fold 1, 2 draws, seed 1; scratch/quick
"""
import argparse
import csv
import time
import warnings
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap
import folds as folds_module
import template_baseline as template
import unit_sets as unit_sets_module
from common import ROOT, quick_path, split_trials, start_run, verdict_prefix
from data import get_session, list_sessions
from decoders import active_units

OUT_CSV = ROOT / "results" / "h6_delay_target.csv"
PREDICTIONS_CSV = ROOT / "results" / "h6_predictions.csv"
WINDOW_OFFSET_S = 0.2
N_CLASSES = 8
CHANCE = 1 / N_CLASSES
SPEED_CHECK = 5.0                    # cm/s
SE_MULTIPLIER = 2.0
MIN_RATE_HZ = 0.5
C_GRID = [10.0 ** k for k in range(-3, 4)]
GRU_SIZES = [16, 32, 64]
GRU_SETTINGS = {"lr": 1e-3, "weight_decay": 1e-2, "batch": 16, "max_epochs": 300, "patience": 30}
SELECTION_SEED = 0
RULE10_MIN_GAIN = 0.01
SEEDS = [1, 2, 3, 4, 5]


# ------------------------------------------------------------------------- windows
def windows(session, table, offset_s):
    """{trial id: bin indices of its delay window}: bins whose start is at or after target
    onset + offset_s, up to and not including the go bin."""
    bin_starts = session["t"] - session["bin_size"] / 2
    out = {}
    for trial_id, row in table.items():
        onset = session["trials"].loc[trial_id, "target_on_time"]
        first = int(np.searchsorted(bin_starts, onset + offset_s, side="left"))
        out[trial_id] = np.arange(first, row["go_bin"])
    return out


def mean_rates(spikes, bin_size, window_bins, trial_ids, units):
    """[n_trials, n_units]: mean rate (Hz) of each unit over each trial's window."""
    return np.array([spikes[window_bins[t]][:, units].mean(0) / bin_size for t in trial_ids])


def sequences(signal, window_bins, trial_ids):
    """List of [n_bins, n_channels] arrays, one per trial."""
    return [signal[window_bins[t]].astype(np.float32) for t in trial_ids]


# ------------------------------------------------------------------------- decoders
def fit_logistic(X_train, y_train, X_val, y_val, X_test):
    """Predicted classes for X_test and the chosen C (validation accuracy; ties -> smaller C;
    frozen rule 10 at the grid edges: one extension, adopted if it gains RULE10_MIN_GAIN)."""
    mu, sd = X_train.mean(0), X_train.std(0) + 1e-6
    z = lambda X: (X - mu) / sd
    score = lambda c: (make_logistic(c).fit(z(X_train), y_train).predict(z(X_val)) == y_val).mean()
    best_c, best_acc = None, -1.0
    for c in C_GRID:
        acc = score(c)
        if acc > best_acc:
            best_c, best_acc = c, acc
    if best_c in (C_GRID[0], C_GRID[-1]):
        extended = best_c / 10 if best_c == C_GRID[0] else best_c * 10
        if score(extended) >= best_acc + RULE10_MIN_GAIN:
            best_c = extended
    return make_logistic(best_c).fit(z(X_train), y_train).predict(z(X_test)), best_c


def make_logistic(c):
    return LogisticRegression(C=c, max_iter=5000)


class _GRUClassifier(nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.out = nn.Linear(hidden, N_CLASSES)

    def forward(self, padded, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)                   # h [1, B, hidden]: state at each last bin
        return self.out(h[0])


def _batch(seqs, mu, sd):
    lengths = torch.tensor([len(s) for s in seqs])
    padded = nn.utils.rnn.pad_sequence([torch.from_numpy((s - mu) / sd) for s in seqs], batch_first=True)
    return padded, lengths


def fit_gru(train_seqs, y_train, val_seqs, y_val, hidden, seed):
    """A GRU classifier trained on train_seqs, early-stopped on validation loss. Returns
    (model, mu, sd, validation accuracy at the kept epoch)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    stacked = np.concatenate(train_seqs)
    mu, sd = stacked.mean(0), stacked.std(0) + 1e-6
    model = _GRUClassifier(stacked.shape[1], hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=GRU_SETTINGS["lr"], weight_decay=GRU_SETTINGS["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()
    val_x, val_len = _batch(val_seqs, mu, sd)
    val_y = torch.from_numpy(np.asarray(y_val)).long()
    y_train = np.asarray(y_train)
    best, best_state, best_acc, bad = np.inf, None, 0.0, 0
    for _ in range(GRU_SETTINGS["max_epochs"]):
        model.train()
        order = rng.permutation(len(train_seqs))
        for b in range(0, len(order), GRU_SETTINGS["batch"]):
            idx = order[b:b + GRU_SETTINGS["batch"]]
            x, lengths = _batch([train_seqs[i] for i in idx], mu, sd)
            loss = loss_fn(model(x, lengths), torch.from_numpy(y_train[idx]).long())
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(val_x, val_len)
            val_loss = float(loss_fn(logits, val_y))
        if val_loss < best - 1e-4:
            best, bad = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_acc = float((logits.argmax(1) == val_y).float().mean())
        else:
            bad += 1
            if bad >= GRU_SETTINGS["patience"]:
                break
    model.load_state_dict(best_state)
    return model, mu, sd, best_acc


def predict_gru(fitted, seqs):
    model, mu, sd, _ = fitted
    model.eval()
    with torch.no_grad():
        x, lengths = _batch(seqs, mu, sd)
        return model(x, lengths).argmax(1).numpy()


def choose_gru_size(train_seqs, y_train, val_seqs, y_val):
    """Hidden size with the best validation accuracy at SELECTION_SEED (ties -> smaller);
    frozen rule 10 at the grid edges: one extension (x2 or /2), adopted if it gains
    RULE10_MIN_GAIN. Returns (size, {size: validation accuracy})."""
    scores = {h: fit_gru(train_seqs, y_train, val_seqs, y_val, h, SELECTION_SEED)[3] for h in GRU_SIZES}
    best = max(GRU_SIZES, key=lambda h: (scores[h], -h))
    if best in (GRU_SIZES[0], GRU_SIZES[-1]):
        extended = best // 2 if best == GRU_SIZES[0] else best * 2
        scores[extended] = fit_gru(train_seqs, y_train, val_seqs, y_val, extended, SELECTION_SEED)[3]
        if scores[extended] >= scores[best] + RULE10_MIN_GAIN:
            best = extended
    return best, scores


# ------------------------------------------------------------------------- statistics
def accuracy_ci(correct_per_seed, counts):
    """Point accuracy and 95% CI of the seed-mean accuracy. correct_per_seed: list of [n]
    0/1 arrays (one entry for a deterministic decoder); counts [B, n] from bootstrap."""
    correct = np.array(correct_per_seed, dtype=float)                   # [S, n]
    point = float(correct.mean())
    resampled = (counts @ correct.T / counts.sum(1, keepdims=True)).mean(1)   # [B]
    return point, bootstrap.percentile_ci(resampled)


def paired_area_effect(pmd_accuracy, m1_accuracy):
    """Part 2 thinned effect and SE (item 13 v2, paired per draw). pmd_accuracy and
    m1_accuracy [n_seeds, n_draws], the same draw's thinned sets. e_sj = PMd - M1;
    d_s = mean over draws; effect = mean of d_s; SE = sqrt(var_draws / n_draws +
    var_seeds(d_s) / n_seeds), var_draws = per-seed sample variance of e_sj (ddof 1)
    averaged over seeds; seed term 0 for 1 seed."""
    e = np.atleast_2d(pmd_accuracy) - np.atleast_2d(m1_accuracy)
    n_seeds, n_draws = e.shape
    d = e.mean(1)
    var_draws = float(e.var(1, ddof=1).mean())
    var_seeds = float(d.var(ddof=1)) if n_seeds > 1 else 0.0
    return float(d.mean()), float(np.sqrt(var_draws / n_draws + var_seeds / n_seeds))


def area_effect(pmd_accuracy, m1_accuracy):
    """Part 2 effect and SE. pmd_accuracy [n_seeds, n_draws]; m1_accuracy [n_seeds].
    d_s = mean over draws of PMd accuracy - M1 accuracy; effect = mean of d_s;
    SE = sqrt(var_draws / n_draws + var_seeds(d_s) / n_seeds), var_draws = per-seed sample
    variance of the draw accuracies (ddof 1) averaged over seeds; seed term 0 for 1 seed."""
    pmd_accuracy, m1_accuracy = np.atleast_2d(pmd_accuracy), np.atleast_1d(m1_accuracy)
    n_seeds, n_draws = pmd_accuracy.shape
    d = pmd_accuracy.mean(1) - m1_accuracy
    var_draws = float(pmd_accuracy.var(1, ddof=1).mean())
    var_seeds = float(d.var(ddof=1)) if n_seeds > 1 else 0.0
    se = float(np.sqrt(var_draws / n_draws + var_seeds / n_seeds))
    return float(d.mean()), se


# ------------------------------------------------------------------------- run
def run(session, quick=False):
    t_start = time.time()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    table = template.trial_table(session)
    primary = windows(session, table, WINDOW_OFFSET_S)
    secondary = windows(session, table, 0.0)
    all_trials = sorted(table)
    excluded = [t for t in all_trials if len(primary[t]) == 0]
    trials = [t for t in all_trials if len(primary[t]) > 0]
    target = {t: table[t]["target"] for t in trials}
    speed = np.linalg.norm(session["velocity"], axis=1)
    moving_in_window = sum(speed[primary[t]].max() > SPEED_CHECK for t in trials)
    lengths = [len(primary[t]) for t in trials]
    print(f"{len(trials)} trials ({len(excluded)} excluded, empty window); primary window "
          f"{min(lengths)}-{max(lengths)} bins; {moving_in_window} trials with speed > {SPEED_CHECK} cm/s in it")

    sets = unit_sets_module.unit_sets(session)
    pairs = sets["pairs"][:2] if quick else sets["pairs"]
    unmatched = sets["pmd_unmatched"][:2] if quick else sets["pmd_unmatched"]
    # Thinned (M1, PMd) counts per draw, built once (seeded per draw) and used by every fold.
    thinned = [unit_sets_module.thinned_spikes(session["spikes"], p, sets["rates"], j) for j, p in enumerate(pairs)]
    ea_train = split_trials(session["trial_ids"])[0]
    thinned_ks = [unit_sets_module.thinned_ks(session["spikes"], ea_train, session["bin_size"], p, j)
                  for j, p in enumerate(pairs)]
    # Descriptive (Willa, 2026-11-08): thinning matched OVERALL training-bin rates, but H6
    # scores the delay window. Per draw, the KS statistic of log delay-window rate (primary
    # window bins of the Experiment A training trials), thinned M1 vs thinned PMd, and each
    # side's median delay-window rate (to say which direction any mismatch favors).
    ea_train_ids = template.trial_ids_in(session, ea_train)
    delay_bins = np.concatenate([primary[t] for t in ea_train_ids if t in primary and len(primary[t]) > 0])
    delay_rate = lambda counts: np.maximum(counts[delay_bins].mean(0) / session["bin_size"], 1e-3)
    delay_ks = []
    for m1_counts, pmd_counts in thinned:
        r_m1, r_pmd = delay_rate(m1_counts), delay_rate(pmd_counts)
        delay_ks.append((float(ks_2samp(np.log(r_m1), np.log(r_pmd)).statistic),
                         float(np.median(r_m1)), float(np.median(r_pmd))))
    seeds = SEEDS[:1] if quick else SEEDS
    all_folds = folds_module.make_folds(session["trial_ids"])
    folds = all_folds[:1] if quick else all_folds

    spikes, bin_size, velocity = session["spikes"], session["bin_size"], session["velocity"]
    predictions = {}                 # name -> {trial: predicted class}
    chosen = []
    for fold in folds:
        split = {name: [t for t in trials if t in set(ids)] for name, ids in
                 [("train", fold.train_trials), ("val", fold.val_trials), ("test", fold.test_trials)]}
        y = {name: np.array([target[t] for t in ids]) for name, ids in split.items()}
        keep = np.flatnonzero(active_units(spikes, fold.train, bin_size, MIN_RATE_HZ))

        def logistic(name, window, units=None, kinematic=False):
            if kinematic:
                X = {k: np.array([velocity[window[t]].mean(0) for t in ids]) for k, ids in split.items()}
            else:
                X = {k: mean_rates(spikes, bin_size, window, ids, units) for k, ids in split.items()}
            pred, c = fit_logistic(X["train"], y["train"], X["val"], y["val"], X["test"])
            predictions.setdefault(name, {}).update(dict(zip(split["test"], pred)))
            return c

        c_all = logistic("logistic all units", primary, keep)
        c_kin = logistic("logistic kinematic control", primary, kinematic=True)
        position, velocity_now = session["position"], velocity
        post_hoc_signals = {"position": position, "position + velocity": np.concatenate([position, velocity_now], 1)}
        for label, signal in post_hoc_signals.items():
            X = {k: np.array([signal[primary[t]].mean(0) for t in ids]) for k, ids in split.items()}
            pred, _ = fit_logistic(X["train"], y["train"], X["val"], y["val"], X["test"])
            predictions.setdefault(f"logistic post hoc control: {label}", {}).update(dict(zip(split["test"], pred)))
        logistic("logistic all units (full window, secondary)", secondary, keep)
        logistic("logistic M1 (unthinned, for unmatched)", primary, sets["M1"])
        for j in range(len(pairs)):
            m1_counts, pmd_counts = thinned[j]
            for area, counts_j in [("M1", m1_counts), ("PMd", pmd_counts)]:
                X = {k: mean_rates(counts_j, bin_size, primary, ids, np.arange(counts_j.shape[1]))
                     for k, ids in split.items()}
                pred, _ = fit_logistic(X["train"], y["train"], X["val"], y["val"], X["test"])
                predictions.setdefault(f"logistic {area} thinned {j}", {}).update(dict(zip(split["test"], pred)))
        for d, units in enumerate(unmatched):
            logistic(f"logistic PMd unmatched {d} (secondary)", primary, units)

        neural = {k: sequences(spikes[:, keep], primary, ids) for k, ids in split.items()}
        kinematic = {k: sequences(velocity, primary, ids) for k, ids in split.items()}
        size, size_scores = choose_gru_size(neural["train"], y["train"], neural["val"], y["val"])
        size_kin, size_kin_scores = choose_gru_size(kinematic["train"], y["train"], kinematic["val"], y["val"])
        post_hoc_seqs = {label: {k: sequences(signal, primary, ids) for k, ids in split.items()}
                         for label, signal in post_hoc_signals.items()}
        post_hoc_sizes = {label: choose_gru_size(seqs["train"], y["train"], seqs["val"], y["val"])[0]
                          for label, seqs in post_hoc_seqs.items()}
        chosen.append({"fold": fold.k, "C_all": c_all, "C_kinematic": c_kin, "gru_hidden": size,
                       "gru_hidden_kinematic": size_kin, "gru_size_val_acc": size_scores,
                       "gru_size_val_acc_kinematic": size_kin_scores, "gru_hidden_post_hoc": post_hoc_sizes})
        for seed in seeds:
            for name, seqs, hidden in ([("GRU all units", neural, size), ("GRU kinematic control", kinematic, size_kin)]
                                       + [(f"GRU post hoc control: {label}", post_hoc_seqs[label], post_hoc_sizes[label])
                                          for label in post_hoc_signals]):
                fitted = fit_gru(seqs["train"], y["train"], seqs["val"], y["val"], hidden, seed)
                predictions.setdefault(f"{name} seed {seed}", {}).update(
                    dict(zip(split["test"], predict_gru(fitted, seqs["test"]))))
            for j in range(len(pairs)):
                for area, counts_j in zip(["M1", "PMd"], thinned[j]):
                    seqs = {k: sequences(counts_j, primary, ids) for k, ids in split.items()}
                    fitted = fit_gru(seqs["train"], y["train"], seqs["val"], y["val"], size, seed)
                    predictions.setdefault(f"GRU {area} thinned {j} seed {seed}", {}).update(
                        dict(zip(split["test"], predict_gru(fitted, seqs["test"]))))
        print(f"fold {fold.k}: C {c_all} (kinematic {c_kin}); GRU hidden {size} (kinematic {size_kin}); "
              f"{time.time() - t_start:.0f} s")

    scored = sorted(set().union(*[set(p) for p in predictions.values()]))
    truth = np.array([target[t] for t in scored])
    correct = {name: np.array([p[t] == target[t] for t in scored]) for name, p in predictions.items()}
    counts = bootstrap.resample_counts(len(scored), bootstrap.N_RESAMPLES)
    rows = []

    def add(quantity, name, point, low="", high="", extra=""):
        rows.append({"quantity": quantity, "name": name, "n_trials": len(scored), "point": point,
                     "ci_low": low, "ci_high": high, "note": extra})

    majority = float(np.bincount(truth, minlength=N_CLASSES).max() / len(truth))
    add("descriptive", "majority-class rate", majority, extra=f"chance {CHANCE}")
    add("descriptive", f"trials with speed > {SPEED_CHECK} cm/s in the primary window", moving_in_window)
    add("descriptive", "trials excluded (empty primary window)", len(excluded))

    # Part 1.
    part1 = {}
    for decoder, neural_names, control_names in [
            ("logistic", ["logistic all units"], ["logistic kinematic control"]),
            ("GRU", [f"GRU all units seed {s}" for s in seeds], [f"GRU kinematic control seed {s}" for s in seeds])]:
        point, (low, high) = accuracy_ci([correct[n] for n in neural_names], counts)
        control_point, (control_low, control_high) = accuracy_ci([correct[n] for n in control_names], counts)
        bar = max(CHANCE, majority, control_point)
        passes = low > bar
        part1[decoder] = passes
        add("part1_accuracy", f"{decoder} all units", point, low, high,
            f"bar {bar:.3f} = max(chance {CHANCE:.3f}, majority {majority:.3f}, control {control_point:.3f}); passes: {passes}")
        add("part1_control", f"{decoder} kinematic control", control_point, control_low, control_high)
    for label in ["position", "position + velocity"]:
        for decoder, names in [("logistic", [f"logistic post hoc control: {label}"]),
                               ("GRU", [f"GRU post hoc control: {label} seed {s}" for s in seeds])]:
            point, (low, high) = accuracy_ci([correct[n] for n in names], counts)
            add("post_hoc_control", f"{decoder} control: {label}", point, low, high,
                "post hoc, descriptive; does not re-decide Part 1")
    point, (low, high) = accuracy_ci([correct["logistic all units (full window, secondary)"]], counts)
    add("secondary", "logistic all units, full window", point, low, high)

    # Part 2.
    def accuracy(name):
        return float(correct[name].mean())

    n_draws = len(pairs)
    lr_pmd = np.array([[accuracy(f"logistic PMd thinned {j}") for j in range(n_draws)]])
    lr_m1 = np.array([[accuracy(f"logistic M1 thinned {j}") for j in range(n_draws)]])
    lr_effect, lr_se = paired_area_effect(lr_pmd, lr_m1)
    part2 = lr_effect > SE_MULTIPLIER * lr_se
    add("part2_effect", "logistic PMd - M1 (thinned, equal firing rate)", lr_effect,
        extra=f"SE {lr_se:.4f}; 2·SE {2 * lr_se:.4f}; passes: {part2}")
    for j in range(n_draws):
        add("part2_detail", f"logistic thinned draw {j} (seed {unit_sets_module.thinning_seed(j)})",
            lr_pmd[0, j] - lr_m1[0, j],
            extra=(f"M1 {lr_m1[0, j]:.3f}, PMd {lr_pmd[0, j]:.3f}; overall-rate KS before {sets['ks_matched'][j]:.3f}, "
                   f"after {thinned_ks[j]:.3f}; delay-window KS after {delay_ks[j][0]:.3f} "
                   f"(median delay rate M1 {delay_ks[j][1]:.2f} Hz, PMd {delay_ks[j][2]:.2f} Hz)"))
    gru_pmd = np.array([[accuracy(f"GRU PMd thinned {j} seed {s}") for j in range(n_draws)] for s in seeds])
    gru_m1 = np.array([[accuracy(f"GRU M1 thinned {j} seed {s}") for j in range(n_draws)] for s in seeds])
    gru_effect, gru_se = paired_area_effect(gru_pmd, gru_m1)
    add("part2_effect_reported", "GRU PMd - M1 (thinned)", gru_effect,
        extra=f"SE {gru_se:.4f}; 2·SE {2 * gru_se:.4f}; reported, not required")
    un = np.array([[accuracy(f"logistic PMd unmatched {d} (secondary)") for d in range(len(unmatched))]])
    m1_unthinned = np.array([accuracy("logistic M1 (unthinned, for unmatched)")])
    un_effect, un_se = area_effect(un, m1_unthinned)
    add("part2_unmatched", "logistic PMd - M1 (unmatched, as the units are)", un_effect,
        extra=f"SE {un_se:.4f}; 2·SE {2 * un_se:.4f}; M1 {m1_unthinned[0]:.3f}; reported next to the verdict")

    out = quick_path(OUT_CSV) if quick else OUT_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    predictions_out = quick_path(PREDICTIONS_CSV) if quick else PREDICTIONS_CSV
    with open(predictions_out, "w", newline="") as f:
        writer = csv.writer(f)
        names = sorted(predictions)
        writer.writerow(["trial", "target"] + names)
        for t in scored:
            writer.writerow([t, target[t]] + [predictions[n].get(t, "") for n in names])

    for row in rows:
        ci = f" [{row['ci_low']:.3f}, {row['ci_high']:.3f}]" if row["ci_low"] != "" else ""
        print(f"  {row['quantity']:22s} {row['name']:52s} {row['point']:.3f}{ci}  {row['note']}")
    print(f"  per-fold choices: {chosen}")
    part1_holds = part1["logistic"] or part1["GRU"]
    print(f"  {verdict_prefix()}H6 Part 1 (target decodable before movement): {'holds' if part1_holds else 'does not hold'} "
          f"(logistic {part1['logistic']}, GRU {part1['GRU']})")
    print(f"  {verdict_prefix()}H6 Part 2 (PMd > M1 per unit at equal firing rate, logistic, thinned): "
          f"{'holds' if part2 else 'does not hold'}; unmatched (as the units are): {un_effect:+.3f}, 2·SE {2 * un_se:.3f}")
    print(f"  {verdict_prefix()}H6: {'supported' if part1_holds and part2 else 'not supported'}")
    print(f"saved {out}, {predictions_out} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fold 1, 2 draws, seed 1; scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true", help="run on a dirty tree (quick checks only)")
    args = parser.parse_args()
    start_run([str(OUT_CSV.relative_to(ROOT)), str(PREDICTIONS_CSV.relative_to(ROOT))],
              allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[0]), quick=args.quick)
