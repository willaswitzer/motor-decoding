"""Experiment E post hoc checks (Willa, 2026-11-12; descriptive, post hoc, after the verdicts; they never
re-decide H4 or H5). Spec: docs/specs/experiment-e-drift-v3.md (frozen) for every shared step.

1. Re-centering control for H5: PC Wiener on the late group, day d's channels moment-matched to day 0's
   on day d's calibration bins (drift.moment_match, the same budget as the aligned arm), then day 0's PCA
   and decoder, with no CCA or Procrustes. Recovery R with its CI next to CCA's and Procrustes's, and the
   paired difference R(CCA) - R(re-centered), on the frozen summary's bootstrap resamples. Channels with zero
   SD on the calibration bins go to day 0's mean (drift.py:378-381). Sensitivity: channels with no spikes on
   the calibration bins but SD > 0 from smoothing leakage also go to day 0's mean. Both counts are reported.
   CCA uses day d's own channels, the control only day 0's, so R(CCA) - R(re-centered) also contains CCA's
   access to new channels: an upper bound on alignment's own contribution.
2. H4 robustness: late - early K with medians instead of means (same resamples), and with means with
   2015-05-12 excluded (its own session bootstrap), for the four deciding decoders.
Both variants (rule 13). Before anything new, the script reproduces the frozen summary's numbers
(R for CCA and Procrustes, the H4 differences, and the cached naive PC Wiener scores) and stops if any
differ.

  python experiments/drift_posthoc.py SCORE_COMMIT    # SCORE_COMMIT: scratch/drift_cache/<commit> (ad81f9a)
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap
import data
import drift
from common import ROOT, log_result, metrics, split_trials, start_run

POSTHOC_CSV = ROOT / "results" / "drift_posthoc.csv"
EXCLUDED_H4 = "ses-CO-20150512"
TOLERANCE = 1e-9


def frozen_summary():
    """{(variant, quantity, decoder): (value, ci_low, ci_high)} from the committed results/drift_summary.csv."""
    out = {}
    with open(drift.SUMMARY_CSV) as f:
        for row in csv.DictReader(f):
            out[(row["variant"], row["quantity"], row["decoder"])] = (row["value"], row["ci_low"], row["ci_high"])
    return out


def check_equal(label, got, frozen):
    """Stop unless got (value, low, high) equals the frozen row's numbers within TOLERANCE."""
    for index in range(3):
        if abs(float(got[index]) - float(frozen[index])) > TOLERANCE:
            raise SystemExit(f"reproduction failed for {label}: got {got}, frozen {frozen}")
    print(f"  reproduced {label}: {float(got[0]):.4f}", flush=True)


def session_groups(infos):
    """The summary's groups dict, built in the same order as drift.summarize builds it."""
    groups = {"early": [], "middle": [], "late": []}
    for session_name in infos:
        groups[drift.group_of(infos[session_name][0])].append(session_name)
    for group in list(groups):
        if not groups[group]:
            del groups[group]
    return groups


def k_per_group(scores, name, groups, boot):
    """({session: point K}, {group: [B, n] K per occurrence}), as drift.summarize's k_values."""
    stats0, stats = scores["stats0"], scores["stats"]
    n_test0, n_trials = scores["n_test0"], scores["n_trials"]
    once0 = np.ones((1, n_test0))
    seeds = sorted(stats0[name])
    r2_0 = drift.r2_rows(drift.by_seeds(stats0[name], seeds), boot.counts0)
    point_0 = drift.r2_rows(drift.by_seeds(stats0[name], seeds), once0)[:, 0]
    point = {}
    per_group = {}
    for group, members in groups.items():
        n = len(members)
        per_session = []
        for session_name in members:
            by_seed = stats[(name, "naive")][session_name]
            once = np.ones((1, n_trials[session_name]))
            p = drift.r2_rows(drift.by_seeds(by_seed, seeds), once)[:, 0]
            point[session_name] = float((p / point_0).mean())
            r2_d = drift.r2_rows(drift.by_seeds(by_seed, seeds), boot.counts[session_name])
            per_session.append(drift.seed_matched_k(r2_d, np.repeat(r2_0, n, axis=1)))
        per_group[group] = drift.gather(per_session, boot.draws[group])
    return point, per_group


def h4_robustness(scores, frozen, rows):
    variant = scores["variant"]
    groups = session_groups(scores["infos"])
    boot = drift.Bootstrap(groups, scores["n_trials"], scores["n_test0"], bootstrap.N_RESAMPLES)
    groups_ex = {}
    for group, members in groups.items():
        kept = []
        for session_name in members:
            if session_name != EXCLUDED_H4:
                kept.append(session_name)
        groups_ex[group] = kept
    boot_ex = drift.Bootstrap(groups_ex, scores["n_trials"], scores["n_test0"], bootstrap.N_RESAMPLES)
    for name in drift.H4_DECODERS:
        point, per_group = k_per_group(scores, name, groups, boot)
        early = drift.values_of(point, groups["early"])
        late = drift.values_of(point, groups["late"])
        mean_diff = float(np.mean(late) - np.mean(early))
        low, high = bootstrap.percentile_ci(per_group["late"].mean(1) - per_group["early"].mean(1))
        check_equal(f"[{variant}] H4 mean difference, {name}", (mean_diff, low, high),
                    frozen[(variant, "H4 mean K(late) - mean K(early)", name)])
        median_diff = float(np.median(late) - np.median(early))
        low, high = bootstrap.percentile_ci(np.median(per_group["late"], axis=1) - np.median(per_group["early"], axis=1))
        rows.append({"variant": variant, "quantity": "H4 median K(late) - median K(early) (post hoc)", "decoder": name,
                     "value": median_diff, "ci_low": low, "ci_high": high,
                     "note": f"same resamples as the frozen H4; CI entirely below 0: {high < 0}"})
        point_ex, per_group_ex = k_per_group(scores, name, groups_ex, boot_ex)
        early_ex = drift.values_of(point_ex, groups_ex["early"])
        late_ex = drift.values_of(point_ex, groups_ex["late"])
        diff_ex = float(np.mean(late_ex) - np.mean(early_ex))
        low, high = bootstrap.percentile_ci(per_group_ex["late"].mean(1) - per_group_ex["early"].mean(1))
        rows.append({"variant": variant, "quantity": f"H4 mean K(late) - mean K(early), {EXCLUDED_H4} excluded (post hoc)",
                     "decoder": name, "value": diff_ex, "ci_low": low, "ci_high": high,
                     "note": f"{len(late_ex)} late sessions, own session bootstrap; CI entirely below 0: {high < 0}"})


RECENTERED = "re-centered"
SPIKE_SILENT = "re-centered, spike-silent channels at day 0's mean (sensitivity)"


def moment_match_spike_silent(Xd, silent, cal_mask, mu0, sd0):
    """drift.moment_match, except that a channel with no spikes on day d's calibration bins is set to day 0's
    mean even if causal smoothing leaked spikes from just before those bins into it (sd_d small but > 0)."""
    out = drift.moment_match(Xd, cal_mask, mu0, sd0)
    for c in range(Xd.shape[1]):
        if silent[c]:
            out[:, c] = mu0[c]
    return out


def recentered_stats(scores, day0, labels0, sessions, sync_later, rows):
    """{arm: {late session: {0: trial stats}}} for the re-centered PC Wiener (drift.moment_match, whose
    zero-SD channels go to day 0's mean, drift.py:378-381) and its spike-silent sensitivity. Also checks that
    the naive PC Wiener rebuilt here equals the cached naive scores, and counts the affected inputs."""
    variant = scores["variant"]
    late = session_groups(scores["infos"])["late"]
    model = day0.models[("PC Wiener", 0)]
    out = {RECENTERED: {}, SPIKE_SILENT: {}}
    n_inputs, n_zero_sd, n_leak_only = 0, 0, 0
    per_session_counts = {}
    for day, path in sessions:
        session_name = path.name.split("_")[1]
        if session_name not in late:
            continue
        drop = []
        if variant != "all units":
            session = data.get_session(path)
            train = split_trials(session["trial_ids"])[0]
            rates = session["spikes"][train].mean(0) / session["bin_size"]
            drop = drift.cluster_drop_pairs(sync_later[session_name], rates)
        if list(drop) != list(scores["infos"][session_name][1]["dropped_units"]):
            raise SystemExit(f"reproduction failed: {session_name} dropped units differ from the scored run")
        d = drift.load_day(path, labels0, drop)
        X = drift.smooth(d["pooled"], day0.channels)
        _, cal_mask, _ = drift.calibration(d)
        bins = drift.test_bins(d)
        naive = bootstrap.trial_stats(d["y"], model.predict(drift.pc_scores(X, day0.pca)), bins)
        cached = scores["stats"][("PC Wiener", "naive")][session_name][0]
        if naive.shape != cached.shape or np.max(np.abs(naive - cached)) > TOLERANCE:
            raise SystemExit(f"reproduction failed: naive PC Wiener on {session_name} differs from the cached scores")
        zero_sd = X[cal_mask].std(0) == 0
        silent = d["pooled"][cal_mask][:, day0.channels].sum(0) == 0
        leak_only = silent & ~zero_sd
        n_inputs += int(day0.channels.sum())
        n_zero_sd += int(zero_sd.sum())
        n_leak_only += int(leak_only.sum())
        per_session_counts[session_name] = [int(zero_sd.sum()), int(leak_only.sum())]
        inputs = {RECENTERED: drift.moment_match(X, cal_mask, day0.mu0, day0.sd0),
                  SPIKE_SILENT: moment_match_spike_silent(X, silent, cal_mask, day0.mu0, day0.sd0)}
        for arm, Xr in inputs.items():
            prediction = model.predict(drift.pc_scores(Xr, day0.pca))
            out[arm][session_name] = {0: bootstrap.trial_stats(d["y"], prediction, bins)}
            m = metrics(d["y"][d["test"]], prediction[d["test"]])
            log_result({"experiment": "drift_posthoc", "session": d["session"]["session"], "decoder": "PC Wiener",
                        "condition": f"{arm} [{variant}]", "seed": 0, "split": "test", **m,
                        "params": json.dumps({"day": day, "variant": variant})})
        print(f"  [{variant}] {session_name} (+{day}) re-centered", flush=True)
    rows.append({"variant": variant, "quantity": "re-centering inputs with zero SD on day d's calibration bins (set to day 0's mean)",
                 "decoder": "", "value": n_zero_sd / n_inputs, "ci_low": "", "ci_high": "",
                 "note": f"{n_zero_sd} of {n_inputs} (day 0 channels x late sessions)"})
    rows.append({"variant": variant, "quantity": "re-centering inputs spike-silent on calibration bins but SD > 0 (smoothing leakage)",
                 "decoder": "", "value": n_leak_only / n_inputs, "ci_low": "", "ci_high": "",
                 "note": f"{n_leak_only} of {n_inputs}; per session [zero SD, leakage only]: {per_session_counts}"})
    return out


def h5_recentering(scores, recentered, frozen, rows):
    """Recovery R for CCA and Procrustes (checked against the frozen summary) and for the re-centering
    controls, on the frozen H5 resamples, with the paired differences."""
    variant = scores["variant"]
    stats0, stats, n_trials = scores["stats0"], scores["stats"], scores["n_trials"]
    groups = session_groups(scores["infos"])
    boot = drift.Bootstrap(groups, n_trials, scores["n_test0"], bootstrap.N_RESAMPLES)
    late = groups["late"]
    n = len(late)
    name = "PC Wiener"
    seeds = sorted(stats0[name])
    once0 = np.ones((1, scores["n_test0"]))
    r2_0 = drift.r2_rows(drift.by_seeds(stats0[name], seeds), boot.counts0).mean(0)
    point_0 = float(drift.r2_rows(drift.by_seeds(stats0[name], seeds), once0).mean())
    arms = {"CCA": "aligned (CCA)", "Procrustes": "aligned (Procrustes)", RECENTERED: None, SPIKE_SILENT: None}
    point_r, boot_r = {}, {}
    for arm, condition in arms.items():
        gains, drops, gains_b, drops_b = [], [], [], []
        for session_name in late:
            once = np.ones((1, n_trials[session_name]))
            naive = stats[(name, "naive")][session_name]
            if condition is None:
                other = recentered[arm][session_name]
            else:
                other = stats[(name, condition)][session_name]
            r_naive = drift.r2_rows(drift.by_seeds(naive, seeds), once).mean()
            r_other = drift.r2_rows(drift.by_seeds(other, seeds), once).mean()
            gains.append(r_other - r_naive)
            drops.append(point_0 - r_naive)
            rn = drift.r2_rows(drift.by_seeds(naive, seeds), boot.counts[session_name]).mean(0)
            ro = drift.r2_rows(drift.by_seeds(other, seeds), boot.counts[session_name]).mean(0)
            gains_b.append(ro - rn)
            drops_b.append(np.repeat(r2_0, n) - rn)
        g = drift.gather(gains_b, boot.draws["late"]).mean(1)
        dr = drift.gather(drops_b, boot.draws["late"]).mean(1)
        point_r[arm] = float(np.mean(gains) / np.mean(drops))
        boot_r[arm] = g / dr
        low, high = bootstrap.percentile_ci(boot_r[arm])
        if condition is not None:
            check_equal(f"[{variant}] H5 recovery R, {arm}", (point_r[arm], low, high),
                        frozen[(variant, f"H5 recovery R [{arm}]", name)])
        else:
            rows.append({"variant": variant, "quantity": f"H5 recovery R [{arm}, no alignment map] (post hoc)",
                         "decoder": name, "value": point_r[arm], "ci_low": low, "ci_high": high,
                         "note": "day d moment-matched to day 0 on its calibration bins; day 0's PCA and decoder; "
                                 "same resamples as the frozen H5"})
            low_g, high_g = bootstrap.percentile_ci(g)
            rows.append({"variant": variant, "quantity": f"H5 late-group gain ({arm} - naive) (post hoc)",
                         "decoder": name, "value": float(np.mean(gains)), "ci_low": low_g, "ci_high": high_g,
                         "note": ""})
    for control in [RECENTERED, SPIKE_SILENT]:
        for arm in ["CCA", "Procrustes"]:
            low, high = bootstrap.percentile_ci(boot_r[arm] - boot_r[control])
            rows.append({"variant": variant, "quantity": f"H5 R({arm}) - R({control}), paired (post hoc)",
                         "decoder": name, "value": point_r[arm] - point_r[control], "ci_low": low, "ci_high": high,
                         "note": "paired on the same session and trial resamples; CCA uses day d's own channels, the "
                                 "control only day 0's, so this is an upper bound on alignment's own contribution"})


def main(score_commit):
    t0 = time.time()
    labels0, drift.ARRAYS0 = drift.electrode_arrays(drift.prep.DAY0_PATH)
    selection = json.loads(drift.SELECTION_JSON.read_text())
    sync_later = json.loads(drift.SYNC_LATER.read_text())
    sessions, _ = drift.later_sessions(False)
    frozen = frozen_summary()
    rows = []
    for variant in drift.VARIANTS:
        scores = drift.load_variant_scores(drift.score_dir(score_commit, variant, False))
        h4_robustness(scores, frozen, rows)
        day0 = drift.Day0(variant, labels0, drift.ARRAYS0, selection, False, False, [])
        print(f"[{variant}] day 0 ready ({time.time() - t0:.0f} s)", flush=True)
        recentered = recentered_stats(scores, day0, labels0, sessions, sync_later, rows)
        h5_recentering(scores, recentered, frozen, rows)
    POSTHOC_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(POSTHOC_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {POSTHOC_CSV} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("score_commit", help="scratch/drift_cache/<commit> written by the scored run (ad81f9a)")
    args = parser.parse_args()
    start_run([str(POSTHOC_CSV.relative_to(ROOT))])
    main(args.score_commit)
