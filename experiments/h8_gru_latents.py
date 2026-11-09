"""H8: does the trained GRU's hidden state recover the population's latent dynamics? Spec
(frozen 2026-11-09): docs/specs/h8-gru-latents-v1.md. Decision rule fixed in advance.

States at the B3 segment bins (94 bins from the first bin at or after target onset - 200 ms)
of all 182 rewarded trials:
  - LFADS factors (B3, 20 dims, seeds 1-5; scratch/lfads_runs, trained on Experiment A
    training trials, checkpointed on validation);
  - trained GRU: Experiment A's cached GRU (hidden 256, seeds 1-5) run statefully over the
    whole session on its causal-smoothed inputs exactly as predict does (net.gru outputs);
  - untrained-GRU control: same architecture and input z-scoring (Experiment A training
    bins), torch seeds 1-5, no training, driven by the same inputs; saturation (fraction of
    |h| > 0.99) and state variance reported for trained and untrained states;
  - PCA reference: centred-Gaussian-smoothed rates (SD 2.5 bins, both directions) of the
    same units, reduced by PCA inside the CCA (descriptive).
Held-out CCA (experiments/cca.py; PCA to 20 dims per side): PRIMARY fit on the Experiment A
training trials, scored on the 28 Experiment A test trials (neither model saw them);
SECONDARY item 9's blocked folds pooled over all 182 trials ("models saw these trials").
Statistic: mean of the top 6 held-out canonical correlations, per GRU seed averaged over the
5 LFADS seeds. Rule: H8 supported only if the trained GRU's statistic > 0.8 AND
(trained - untrained, paired by GRU seed) > 2·SE, SE = SD of the paired differences / sqrt(5).
Rule 13: the same against the without-duplicates LFADS factors (day0dedup), with the
untrained control and PCA on the 92 units (the trained GRU is unchanged).
Rotational clause (descriptive): B2's jPCA pipeline on the trained GRU's condition-averaged
hidden states (onset-aligned, Experiment A training trials, -40 to +160 ms, top 6 PCs, 100
TME surrogates with the moment-match gate), per seed. The states are not firing rates, so
normalization divides each unit by its range (B2's 5 Hz soft-normalization constant has no
meaning for GRU states; constant 0 here).

Outputs: results/h8_gru_latents.csv and the verdict line.

Usage:  python experiments/h8_gru_latents.py
"""
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import baselines_figures
import cca
import channel_loss_random as channel_loss
import dynamics
import experiment_b_dynamics as b2
import folds as folds_module
import template_baseline as template
from common import ROOT, split_trials, start_run, verdict_prefix
from data import get_session, list_sessions
from decoders import active_units, causal_gaussian_smooth
from decoders.rnn import GRUDecoder

OUT_CSV = ROOT / "results" / "h8_gru_latents.csv"
RUNS = ROOT / "scratch" / "lfads_runs"
SEG_BINS = 94
DIMS = 20
TOP = 6
THRESHOLD = 0.8
SEEDS = [1, 2, 3, 4, 5]
N_SURROGATES = 100


def gru_states(net, Xz, block=5000):
    """Hidden states [T, hidden] of net.gru run statefully over the whole session."""
    out, h = [], None
    with torch.no_grad():
        for s in range(0, Xz.shape[0], block):
            z, h = net.gru(torch.from_numpy(Xz[None, s:s + block]), h)
            out.append(z[0].numpy())
    return np.concatenate(out)


def statistic(held):
    return float(np.mean(np.sort(held)[::-1][:TOP]))


def run(session):
    spikes, bin_size, velocity = session["spikes"], session["bin_size"], session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(spikes, train, bin_size, channel_loss.MIN_RATE_HZ)
    features = causal_gaussian_smooth(spikes[:, keep], channel_loss.SMOOTH_SD_BINS)
    table = template.trial_table(session)
    starts = session["t"] - bin_size / 2
    order = {name: template.trial_ids_in(session, m) for name, m in [("train", train), ("valid", val), ("test", test)]}
    all_ids = order["train"] + order["valid"] + order["test"]                 # LFADS file order
    seg = {t: int(np.searchsorted(starts, session["trials"].loc[t, "target_on_time"] - 0.2, side="left")) + np.arange(SEG_BINS)
           for t in all_ids}
    # Must be B3's segments exactly (lfads/make_day0.py).
    saved = np.load(ROOT / "scratch" / "lfads_data" / "day0_segments.npz")
    assert all(np.array_equal(saved[name], np.array([seg[t] for t in ids])) for name, ids in order.items())
    rates_ea = spikes[train].mean(0) / bin_size
    dup_pairs = [p["units"] for p in json.loads((ROOT / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
                 if p["flag"] == "duplicate"]
    drop = sorted({min(p, key=lambda u: rates_ea[u]) for p in dup_pairs})
    keep_idx = np.flatnonzero(keep)
    rows = []

    def lfads_factors(dataset, seed):
        with h5py.File(RUNS / f"{dataset}_seed{seed}" / f"lfads_output_{dataset}.h5", "r") as f:
            stacked = np.concatenate([f[f"{s}_factors"][()] for s in ["train", "valid", "test"]])
        return {t: stacked[k] for k, t in enumerate(all_ids)}                   # trial -> [94, 20]

    def at_segments(states):
        return {t: states[seg[t]] for t in all_ids}

    def stack(per_trial, ids):
        return np.concatenate([per_trial[t] for t in ids])

    def primary(X, Y):
        held, _ = cca.held_out_cca(stack(X, order["train"]), stack(Y, order["train"]),
                                   stack(X, order["test"]), stack(Y, order["test"]), DIMS)
        return held

    def blocked(X, Y):
        us, vs = [], []
        for fold in folds_module.make_folds(session["trial_ids"]):
            fit = [t for t in all_ids if t not in set(fold.test_trials)]
            held_ids = [t for t in all_ids if t in set(fold.test_trials)]
            u, v = cca.variates(stack(X, fit), stack(Y, fit), stack(X, held_ids), stack(Y, held_ids), DIMS)
            us.append(u); vs.append(v)
        u, v = np.concatenate(us), np.concatenate(vs)
        return np.array([np.corrcoef(u[:, i], v[:, i])[0, 1] for i in range(u.shape[1])])

    for variant, dataset, units in [("all units", "day0", keep_idx), ("without duplicates (rule 13)", "day0dedup", np.setdiff1d(keep_idx, drop))]:
        unit_mask = np.isin(np.arange(spikes.shape[1]), units)
        inputs = causal_gaussian_smooth(spikes[:, unit_mask], channel_loss.SMOOTH_SD_BINS)
        factors = {s: lfads_factors(dataset, s) for s in SEEDS}
        trained, untrained, saturation = {}, {}, {}
        for seed in SEEDS:
            model = baselines_figures.cached_deep_model("GRU", seed, features, velocity, train, val, session, keep)
            model.net.eval()
            Xz = ((features - model.x_mu) / model.x_sd).astype(np.float32)
            h = gru_states(model.net, Xz)
            trained[seed] = at_segments(h)
            control = GRUDecoder(**channel_loss.CONFIG["GRU"], seed=seed)
            mu, sd = inputs[train].mean(0), inputs[train].std(0) + 1e-6
            torch.manual_seed(seed)
            net = control._build_net(inputs.shape[1])
            net.eval()
            hu = gru_states(net, ((inputs - mu) / sd).astype(np.float32))
            untrained[seed] = at_segments(hu)
            for name, states in [("trained", h), ("untrained", hu)]:
                seg_states = np.concatenate([states[seg[t]] for t in all_ids])
                saturation.setdefault(name, []).append((float((np.abs(seg_states) > 0.99).mean()),
                                                        float(seg_states.var(0).mean())))
        centred = gaussian_filter1d(spikes[:, unit_mask].astype(float), 2.5, axis=0, mode="nearest") / bin_size
        pca_ref = at_segments(centred)

        for split_name, scorer in [("primary: Experiment A test trials (unseen by both models)", primary),
                                   ("secondary: blocked folds, pooled (models saw these trials)", blocked)]:
            per_seed = {}
            for label, source in [("trained GRU", trained), ("untrained GRU", untrained)]:
                per_seed[label] = []
                for s in SEEDS:
                    values = [scorer(source[s], factors[f]) for f in SEEDS]
                    per_seed[label].append(float(np.mean([statistic(v) for v in values])))
                    if label == "trained GRU" and s == SEEDS[0]:
                        first = np.mean(values, axis=0)[:TOP]
                rows.append({"variant": variant, "split": split_name, "comparison": f"{label} vs LFADS factors",
                             "statistic_mean": float(np.mean(per_seed[label])),
                             "per_seed": " ".join(f"{v:.3f}" for v in per_seed[label]), "note": ""})
            diff = np.array(per_seed["trained GRU"]) - np.array(per_seed["untrained GRU"])
            se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
            rows.append({"variant": variant, "split": split_name, "comparison": "trained - untrained (paired by seed)",
                         "statistic_mean": float(diff.mean()), "per_seed": " ".join(f"{v:.3f}" for v in diff),
                         "note": f"SE {se:.4f}; 2·SE {2 * se:.4f}; trained rho1-6 (GRU seed 1, mean over LFADS seeds) "
                                 + " ".join(f"{r:.3f}" for r in first)})
            pca_lfads = float(np.mean([statistic(scorer(pca_ref, factors[f])) for f in SEEDS]))
            gru_pca = float(np.mean([statistic(scorer(trained[s], pca_ref)) for s in SEEDS]))
            rows.append({"variant": variant, "split": split_name, "comparison": "PCA reference (centred rates) vs LFADS factors",
                         "statistic_mean": pca_lfads, "per_seed": "", "note": "descriptive"})
            rows.append({"variant": variant, "split": split_name, "comparison": "trained GRU vs PCA reference (centred rates)",
                         "statistic_mean": gru_pca, "per_seed": "", "note": "descriptive: if this matches 'trained GRU vs LFADS', the factors add nothing"})
            if split_name.startswith("primary"):
                trained_mean = float(np.mean(per_seed["trained GRU"]))
                supported = trained_mean > THRESHOLD and diff.mean() > 2 * se
                rows.append({"variant": variant, "split": split_name, "comparison": "VERDICT (frozen rule)" if variant == "all units" else "rule applied (rule 13 line, no verdict)",
                             "statistic_mean": trained_mean, "per_seed": "",
                             "note": f"supported: {supported} (trained {trained_mean:.3f} > {THRESHOLD}: {trained_mean > THRESHOLD}; "
                                     f"trained - untrained {diff.mean():.3f} > 2·SE {2 * se:.3f}: {diff.mean() > 2 * se})"})
        for name, values in saturation.items():
            rows.append({"variant": variant, "split": "state check", "comparison": f"{name} GRU states",
                         "statistic_mean": float(np.mean([v[0] for v in values])), "per_seed": " ".join(f"{v[0]:.3f}" for v in values),
                         "note": "fraction |h| > 0.99 (saturation); mean state variance " + " ".join(f"{v[1]:.4f}" for v in values)})
        print(f"  {variant}: CCA done")

    # Rotational clause (descriptive): jPCA + TME on the trained GRU's condition-averaged states.
    train_ids = template.trial_ids_in(session, train)
    onsets = {t: template.movement_onset_bin(velocity, table[t])[0] for t in train_ids}
    rng = np.random.default_rng(0)
    for seed in SEEDS:
        model = baselines_figures.cached_deep_model("GRU", seed, features, velocity, train, val, session, keep)
        h = gru_states(model.net, ((features - model.x_mu) / model.x_sd).astype(np.float32))
        D, _ = b2.condition_average(h, table, sorted(onsets), onsets, b2.B2_OFFSETS, np.arange(h.shape[1]))
        Z = dynamics.soft_normalize(D, constant=0.0)
        real = dynamics.jpca(dynamics.top_pcs(Z), bin_size)
        tme = dynamics.tme_fit(Z)
        errors = dynamics.tme_moment_errors(Z, tme)
        shares = np.array([dynamics.jpca(dynamics.top_pcs(dynamics.tme_sample(tme, rng)), bin_size)["rotational_share"]
                           for _ in range(N_SURROGATES)])
        valid = max(errors) < 0.05
        rows.append({"variant": "all units", "split": "rotational clause (descriptive)", "comparison": f"trained GRU seed {seed} jPCA",
                     "statistic_mean": real["rotational_share"], "per_seed": "",
                     "note": (f"frequency {real['frequency_hz']:.2f} Hz; TME moment errors {max(errors):.1e}; "
                              + (f"real exceeds {np.mean(shares < real['rotational_share']) * 100:.0f}% of {N_SURROGATES} surrogates "
                                 f"(median {np.median(shares):.3f})" if valid else "no null: TME failed the moment-match gate"))})
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"  [{r['variant'][:12]:12s}] {r['split'][:24]:24s} {r['comparison']:52s} {r['statistic_mean']:+.3f}  {r['per_seed']}  {r['note']}")
    verdict = [r for r in rows if r["comparison"] == "VERDICT (frozen rule)"][0]
    print(f"  {verdict_prefix()}H8: {'supported' if 'supported: True' in verdict['note'] else 'not supported'} ({verdict['note']})")
    print(f"saved {OUT_CSV}")


if __name__ == "__main__":
    start_run([str(OUT_CSV.relative_to(ROOT))])
    run(get_session(list_sessions().path[0]))
