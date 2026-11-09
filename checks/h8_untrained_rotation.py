"""Descriptive, post hoc (Willa, 2026-11-09; no verdict): does an UNTRAINED GRU driven by the
same spikes also rotate? H8's rotational clause found rotation in the trained GRU's
condition-averaged hidden states (jPCA share 0.75-0.77, above 94-98% of TME surrogates). A
random recurrent net driven by rotating population activity may rotate too, so the trained
GRU's rotations count as learned only if they clearly exceed this control.

Identical pipeline to experiments/h8_gru_latents.py's rotational clause: untrained GRU
(Experiment A's GRU architecture, input z-scoring on Experiment A training bins, torch seeds
1-5, no training) run statefully over the session on the causal-smoothed inputs of the 100
units; onset-aligned condition averages on Experiment A training trials, -40 to +160 ms; each
unit divided by its range (constant 0); top 6 PCs; jPCA; 100 TME surrogates behind the
moment-match gate. The trained GRU's rows are read from results/h8_gru_latents.csv.

Usage:  python checks/h8_untrained_rotation.py     # writes checks/h8_untrained_rotation.json
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as channel_loss
import dynamics
import experiment_b_dynamics as b2
import h8_gru_latents as h8
import template_baseline as template
from common import split_trials
from data import get_session, list_sessions
from decoders import active_units, causal_gaussian_smooth
from decoders.rnn import GRUDecoder

OUT_JSON = REPO / "checks" / "h8_untrained_rotation.json"


def main():
    session = get_session(list_sessions().path[0])
    spikes, bin_size, velocity = session["spikes"], session["bin_size"], session["velocity"]
    train = split_trials(session["trial_ids"])[0]
    keep = active_units(spikes, train, bin_size, channel_loss.MIN_RATE_HZ)
    inputs = causal_gaussian_smooth(spikes[:, keep], channel_loss.SMOOTH_SD_BINS)
    table = template.trial_table(session)
    train_ids = template.trial_ids_in(session, train)
    onsets = {t: template.movement_onset_bin(velocity, table[t])[0] for t in train_ids}
    mu, sd = inputs[train].mean(0), inputs[train].std(0) + 1e-6
    rng = np.random.default_rng(0)
    untrained = []
    for seed in h8.SEEDS:
        torch.manual_seed(seed)
        net = GRUDecoder(**channel_loss.CONFIG["GRU"], seed=seed)._build_net(inputs.shape[1])
        net.eval()
        h = h8.gru_states(net, ((inputs - mu) / sd).astype(np.float32))
        D, _ = b2.condition_average(h, table, sorted(onsets), onsets, b2.B2_OFFSETS, np.arange(h.shape[1]))
        Z = dynamics.soft_normalize(D, constant=0.0)
        real = dynamics.jpca(dynamics.top_pcs(Z), bin_size)
        tme = dynamics.tme_fit(Z)
        errors = dynamics.tme_moment_errors(Z, tme)
        shares = np.array([dynamics.jpca(dynamics.top_pcs(dynamics.tme_sample(tme, rng)), bin_size)["rotational_share"]
                           for _ in range(h8.N_SURROGATES)])
        untrained.append({"seed": seed, "rotational_share": real["rotational_share"], "frequency_hz": real["frequency_hz"],
                          "tme_max_moment_error": max(errors), "gate_passed": max(errors) < 0.05,
                          "percentile_vs_surrogates": float(np.mean(shares < real["rotational_share"]) * 100),
                          "surrogate_median": float(np.median(shares))})
    trained = []
    for row in csv.DictReader(open(REPO / "results" / "h8_gru_latents.csv")):
        if row["split"] == "rotational clause (descriptive)":
            pct = re.search(r"exceeds (\d+)%", row["note"])
            trained.append({"seed": int(row["comparison"].split("seed ")[1].split()[0]),
                            "rotational_share": float(row["statistic_mean"]),
                            "percentile_vs_surrogates": float(pct.group(1)) if pct else None})
    t_share = np.array([r["rotational_share"] for r in trained])
    u_share = np.array([r["rotational_share"] for r in untrained])
    diff = t_share - u_share
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    result = {"untrained": untrained, "trained": trained,
              "trained_minus_untrained_share": {"mean": float(diff.mean()), "se": se, "per_seed": diff.tolist()}}
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print("DESCRIPTIVE (post hoc). Rotational share (jPCA), condition-averaged GRU states:")
    for t, u in zip(trained, untrained):
        print(f"  seed {u['seed']}: trained {t['rotational_share']:.3f} (>{t['percentile_vs_surrogates']:.0f}% TME)   "
              f"untrained {u['rotational_share']:.3f} (>{u['percentile_vs_surrogates']:.0f}% TME, {u['frequency_hz']:.2f} Hz, "
              f"gate {'pass' if u['gate_passed'] else 'FAIL'})")
    print(f"  trained - untrained: {diff.mean():+.3f} (SE {se:.4f}; 2·SE {2 * se:.4f}); saved {OUT_JSON}")


if __name__ == "__main__":
    main()
