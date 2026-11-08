"""Template baselines (audit item 27): how much of the decoders' R² can replaying the
average reach for the cued target explain?

Rule fixed before any result (decision log, 2026-11-08, "Template baselines: alignment
rule"):
  - A template is the mean, over TRAINING trials only, of one target's velocity as a
    function of bin offset from an alignment event. It covers the offsets where at least
    half of that target's training trials have data; outside that window the prediction
    is zero velocity.
  - Fair template: aligned to the go cue; it uses only target identity (available online
    from target onset), the go-cue time and training data, never the test trial's
    kinematics. Amended 2026-11-08 (before any result): it predicts zero for bins strictly
    before the go bin, because the go-cue time is not known online until the cue occurs;
    the go bin itself and later use the template (with bin-end labels the cue has occurred
    by the go bin's label time).
  - Oracle template: aligned to each trial's movement onset, the first bin at or after the
    go cue where speed exceeds ONSET_FRACTION of that trial's peak speed after the go cue
    (same rule for training and test trials; a trial with no such bin is aligned to its go
    cue and counted). It uses test kinematics, so it is an upper bound on replaying
    stereotyped reaches, not a fair baseline.
  - Scored on the decoders' test bins (rewarded test trials) with R², per-axis R² and
    correlation, MAE; plus movement-only R² on bins with true speed > 10 cm/s, and 5 cm/s
    as a sensitivity check.

Usage:  python experiments/template_baseline.py
        python experiments/template_baseline.py --quick     # every output to scratch/quick
"""
import argparse
import json

import numpy as np

from common import log_result, metrics, read_results, split_trials, start_run, verdict_prefix

ONSET_FRACTION = 0.15          # onset: speed above 15% of the trial's peak after the go cue
MIN_COVERAGE = 0.5             # a template offset needs at least half of the target's trials
MOVING_SPEEDS = [10.0, 5.0]    # cm/s: movement-only R² (10 is the item-26 threshold)
VARIANTS = {"fair": "Template (fair, go cue)", "oracle": "Template (oracle, onset)"}


def trial_table(session):
    """
    {trial id: {"bins": int array of the trial's bins, "target": int, "go_bin": int}} for
    every rewarded trial. The go bin is the bin whose interval [center - bin/2,
    center + bin/2) contains the go cue.
    """
    centers = session["t"]
    bin_starts = centers - session["bin_size"] / 2
    trials = session["trials"]
    table = {}
    for trial_id in np.unique(session["trial_ids"][session["trial_ids"] >= 0]):
        row = trials.loc[trial_id]
        go_bin = int(np.searchsorted(bin_starts, row["go_cue_time"], side="right") - 1)
        table[int(trial_id)] = {"bins": np.flatnonzero(session["trial_ids"] == trial_id),
                                "target": int(row["target_id"]), "go_bin": go_bin}
    return table


def movement_onset_bin(velocity, trial):
    """
    First bin at or after the trial's go bin where speed exceeds ONSET_FRACTION of the
    trial's peak speed after the go cue. velocity [T, 2] cm/s.
    Returns (onset bin, found); found is False when no bin qualifies (go bin is returned).
    """
    after_go = trial["bins"][trial["bins"] >= trial["go_bin"]]
    speed = np.linalg.norm(velocity[after_go], axis=1)
    above = np.flatnonzero(speed > ONSET_FRACTION * speed.max())
    if len(above) == 0:
        return trial["go_bin"], False
    return int(after_go[above[0]]), True


def alignment_bins(table, velocity, variant):
    """
    {trial id: alignment bin} for one template variant, plus the number of trials whose
    onset was not found (aligned to the go cue instead; always 0 for the fair variant).
    """
    aligned = {}
    n_fallbacks = 0
    for trial_id, trial in table.items():
        if variant == "fair":
            aligned[trial_id] = trial["go_bin"]
        else:
            onset, found = movement_onset_bin(velocity, trial)
            aligned[trial_id] = onset
            if not found:
                n_fallbacks += 1
    return aligned, n_fallbacks


def build_templates(velocity, table, aligned, train_ids):
    """
    {target: {offset: mean velocity [2]}} from training trials only. An offset is kept
    when at least MIN_COVERAGE of that target's training trials have a bin there.
    """
    sums = {}
    counts = {}
    n_trials = {}
    for trial_id in train_ids:
        trial = table[trial_id]
        target = trial["target"]
        n_trials[target] = n_trials.get(target, 0) + 1
        target_sums = sums.setdefault(target, {})
        target_counts = counts.setdefault(target, {})
        for bin_index in trial["bins"]:
            offset = int(bin_index - aligned[trial_id])
            if offset not in target_sums:
                target_sums[offset] = np.zeros(2)
                target_counts[offset] = 0
            target_sums[offset] += velocity[bin_index]
            target_counts[offset] += 1

    templates = {}
    for target in sums:
        templates[target] = {}
        for offset in sums[target]:
            if counts[target][offset] >= MIN_COVERAGE * n_trials[target]:
                templates[target][offset] = sums[target][offset] / counts[target][offset]
    return templates


def predict(templates, table, aligned, trial_ids, n_bins, zero_before_go=False):
    """
    Template prediction [n_bins, 2] for the given trials: the trial's target template at
    each bin's offset from the alignment bin; zero outside the template window and outside
    these trials. zero_before_go: also zero for bins strictly before the trial's go bin
    (the fair template, so it never uses the go-cue time before the cue occurs).
    """
    prediction = np.zeros((n_bins, 2), dtype=np.float32)
    for trial_id in trial_ids:
        trial = table[trial_id]
        template = templates[trial["target"]]
        for bin_index in trial["bins"]:
            if zero_before_go and bin_index < trial["go_bin"]:
                continue
            offset = int(bin_index - aligned[trial_id])
            if offset in template:
                prediction[bin_index] = template[offset]
    return prediction


def score(velocity, prediction, test):
    """
    Full test-bin metrics, plus metrics on test bins with true speed above each
    MOVING_SPEEDS threshold. Each entry also records its bin count (n_bins); a subset with
    fewer than 2 bins gets no metrics, rather than statistics of an empty set.
    """
    scores = {"clean": dict(metrics(velocity[test], prediction[test]), n_bins=int(test.sum()))}
    speed = np.linalg.norm(velocity, axis=1)
    for threshold in MOVING_SPEEDS:
        moving = test & (speed > threshold)
        if moving.sum() >= 2:
            scores[f"moving_above_{int(threshold)}cms"] = dict(metrics(velocity[moving], prediction[moving]),
                                                               n_bins=int(moving.sum()))
    return scores


def trial_ids_in(session, mask):
    """Sorted ids of the rewarded trials whose bins fall in a split mask."""
    ids = []
    for trial_id in np.unique(session["trial_ids"][mask]):
        ids.append(int(trial_id))
    return sorted(ids)


def run(session):
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    table = trial_table(session)
    train_ids = trial_ids_in(session, train)
    test_ids = trial_ids_in(session, test)
    print(f"{session['session']}: label time {session.get('label_time', 'bin_center')} | "
          f"{len(train_ids)} training trials, {len(test_ids)} test trials, {int(test.sum())} test bins")

    results = {}
    for variant, name in VARIANTS.items():
        aligned, n_fallbacks = alignment_bins(table, velocity, variant)
        templates = build_templates(velocity, table, aligned, train_ids)
        # The fair template is causal: zero before the go bin (decision log amendment).
        if variant == "fair":
            zero_before_go = True
        else:
            zero_before_go = False
        prediction = predict(templates, table, aligned, test_ids, len(velocity), zero_before_go)
        scores = score(velocity, prediction, test)
        results[variant] = scores
        print(f"  {name}: onset fallbacks {n_fallbacks}")
        for condition, values in scores.items():
            print(f"    {condition:20s} R² {values['r2']:.4f} (x {values['r2_x']:.4f}, y {values['r2_y']:.4f}) "
                  f"MAE {values['mae_cm_s']:.3f} cm/s, {values['n_bins']} bins")
            rounded = {}
            for key, value in values.items():
                if key != "n_bins":
                    rounded[key] = round(value, 4)
            params = {"variant": variant, "onset_fraction": ONSET_FRACTION, "min_coverage": MIN_COVERAGE,
                      "onset_fallbacks": n_fallbacks, "n_bins": values["n_bins"],
                      "zero_before_go": zero_before_go}
            log_result({"experiment": "template_baseline", "session": session["session"], "decoder": name,
                        "condition": condition, "seed": 0, "split": "test", "params": json.dumps(params),
                        **rounded})

    # Next to Experiment A's reported seeds (rows of the same label regime only).
    a_rows = {}
    for row in read_results():
        if row["experiment"] == "baselines" and row["session"] == session["session"] and row["condition"] == "clean":
            if row["decoder"] in ("Wiener", "Kalman") or row["seed"] in ("1", "2", "3", "4", "5"):
                a_rows.setdefault(row["decoder"], []).append(float(row["r2"]))
    print(f"\n  {verdict_prefix()}test R²: templates next to Experiment A (seeds 1-5 for deep decoders)")
    for variant, name in VARIANTS.items():
        print(f"  {name:28s} {results[variant]['clean']['r2']:.4f}")
    for decoder in ["Wiener", "Kalman", "GRU", "Transformer"]:
        if decoder in a_rows:
            print(f"  {decoder:28s} {np.mean(a_rows[decoder]):.4f} ({len(a_rows[decoder])} rows)")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="every output to scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run on a dirty tree (quick checks only); rows carry -dirty")
    args = parser.parse_args()
    from data import get_session, list_sessions
    start_run([], allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[0]))
