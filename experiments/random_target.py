"""Item 28: decoding on monkey M's random-target (RT) sessions. Spec (frozen 2026-11-11):
docs/specs/item28-random-target-v3.md. DESCRIPTIVE: no hypothesis is tested here.

Per RT session (data.py loads these files unchanged; the session's own Experiment A split):
  1. Settings re-selected by item 15's procedure (replication.py: per_area.fit_linear for Wiener
     and Kalman; GRU {128, 256, 512} and Transformer {32, 64, 128} with seed 0, rule 10 at the
     edges). Every validation score is logged.
  2. Seeds 1-5 of GRU and Transformer, seeds 1-3 of GRU+dropout and Transformer+dropout; cached.
  3. Baselines from training reaches only: (iii) speed-profile template (the headline "task
     structure"), (i) oracle-target template (uses the reach endpoint; labelled oracle), (iv) zero.
  4. Experiment A test block: R² per decoder and baseline (all bins; > 10 cm/s) with trial CIs;
     margins over (iii) and (i) with paired trial-bootstrap CIs, on all test trials and on the
     test trials with go-cue times.
  5. Testability floor (item 15's). Below it, 6 and 7 are "not testable" for that session.
  6. RT robustness: H1's design (50% zeroed random loss, channel_loss_random's draws, warm start),
     seeds 1-3, H1's three parts by the frozen functions; descriptive.
  7. Ranking: blocked 5-fold CV as item 15 (deep seeds 1-5, spec v3) ("deep > linear" if both deep seed means exceed both
     linear in every fold).
  Rule 13: 2-7 repeated without duplicates (item 15's cluster rule; checks/unit_synchrony_rt.json),
  same settings, own models.
Outputs: results/random_target.csv; results.csv rows (experiment "random_target"); a run adds
models to the cache, so frozen rule 12's hook runs the suite.

Usage:  python experiments/random_target.py            # all 6 sessions
        python experiments/random_target.py --quick    # plumbing check: 1 session, tiny settings, scratch/quick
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
import channel_loss_random as h1
import folds as folds_module
import per_area
import replication
from common import QUICK_DIR, ROOT, log_result, metrics, quick_path, split_trials, start_run, verdict_prefix
from data import DATA_DIR, get_session
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

OUT_CSV = ROOT / "results" / "random_target.csv"
SYNCHRONY = ROOT / "checks" / "unit_synchrony_rt.json"
RT_SESSIONS = ["20140114", "20140115", "20140116", "20140214", "20140221", "20140224"]
PLAIN_SEEDS = [1, 2, 3, 4, 5]
DROPOUT_SEEDS = [1, 2, 3]                 # CHOICE 4's seeds; the dropout variants are trained on these only
ROBUSTNESS_SEEDS = [1, 2, 3]
CV_SEEDS = [1, 2, 3, 4, 5]                # spec v3: blocked-CV seeds 1-5 (v2's 1-3 reverted)
MIN_COVERAGE = 0.5                        # template_baseline's rule: an offset needs half of the reaches used
MIN_DISTANCE_CM = 1.0                     # oracle profile: reaches shorter than this are not used to build it
MOVING = 10.0
LINEAR = ["Wiener", "Kalman"]
PLAIN = ["GRU", "Transformer"]
DROPOUT = ["GRU+dropout", "Transformer+dropout"]
DECODERS = LINEAR + PLAIN + DROPOUT
SPEED = "Speed-profile template (iii)"
ORACLE = "Oracle-target template (i; uses the reach endpoint)"
ZERO = "Zero (iv)"


def session_path(day):
    return DATA_DIR / f"sub-M_ses-RT-{day}_behavior+ecephys.nwb"


# ----------------------------------------------------------------------------- reach structure
def reach_table(session):
    """{trial id: {"bins": the trial's bins, "reaches": [reach, ...]}} for every rewarded trial.
    A reach is {"go_bin", "bins", "d"}: its go bin (the bin whose interval [center - bin/2,
    center + bin/2) holds the go cue, as template_baseline.trial_table), its bins (go bin up to the
    next reach's go bin, the last reach to the trial's last bin), and its displacement d [2] = cursor
    position at the next go bin (last reach: at the trial's last bin) minus position at its go bin.
    A trial with no finite go-cue time has no reaches."""
    bin_starts = session["t"] - session["bin_size"] / 2
    position = session["position"]
    table = {}
    for trial_id in np.unique(session["trial_ids"][session["trial_ids"] >= 0]):
        bins = np.flatnonzero(session["trial_ids"] == trial_id)
        cues = np.asarray(session["trials"].loc[trial_id]["go_cue_time_array"], dtype=float).ravel()
        cues = np.sort(cues[np.isfinite(cues)])
        go_bins = []
        for cue in cues:
            go_bins.append(int(np.searchsorted(bin_starts, cue, side="right") - 1))
        reaches = []
        for k, go_bin in enumerate(go_bins):
            if k + 1 < len(go_bins):
                end_bin = go_bins[k + 1]
                reach_bins = bins[(bins >= go_bin) & (bins < end_bin)]
            else:
                end_bin = int(bins[-1])
                reach_bins = bins[bins >= go_bin]
            d = (position[end_bin] - position[go_bin]).astype(np.float64)
            reaches.append({"go_bin": go_bin, "bins": reach_bins, "d": d})
        table[int(trial_id)] = {"bins": bins, "reaches": reaches}
    return table


def build_speed_template(velocity, table, train_ids):
    """(iii) {offset: mean velocity [2]} over the training reaches, offset = bin - the reach's go
    bin; an offset is kept when at least MIN_COVERAGE of the training reaches have a bin there."""
    sums, counts = {}, {}
    n_reaches = 0
    for trial_id in train_ids:
        for reach in table[trial_id]["reaches"]:
            n_reaches += 1
            for b in reach["bins"]:
                offset = int(b - reach["go_bin"])
                if offset not in sums:
                    sums[offset] = np.zeros(2)
                    counts[offset] = 0
                sums[offset] += velocity[b]
                counts[offset] += 1
    template = {}
    for offset in sums:
        if counts[offset] >= MIN_COVERAGE * n_reaches:
            template[offset] = sums[offset] / counts[offset]
    return template


def build_oracle_profile(velocity, table, train_ids):
    """(i) {offset: p} with p = mean over training reaches with |d| >= MIN_DISTANCE_CM of
    (v . d) / |d|² (velocity along the reach direction per cm of reach distance); the coverage
    rule counts those reaches only."""
    sums, counts = {}, {}
    n_reaches = 0
    for trial_id in train_ids:
        for reach in table[trial_id]["reaches"]:
            distance_sq = float(reach["d"] @ reach["d"])
            if distance_sq < MIN_DISTANCE_CM ** 2:
                continue
            n_reaches += 1
            for b in reach["bins"]:
                offset = int(b - reach["go_bin"])
                if offset not in sums:
                    sums[offset] = 0.0
                    counts[offset] = 0
                sums[offset] += float(velocity[b] @ reach["d"]) / distance_sq
                counts[offset] += 1
    profile = {}
    for offset in sums:
        if counts[offset] >= MIN_COVERAGE * n_reaches:
            profile[offset] = sums[offset] / counts[offset]
    return profile


def predict_template(kind, template, table, trial_ids, n_bins):
    """[n_bins, 2] prediction for the given trials: each reach's bins get the template at their
    offset from the reach's go bin (kind "speed": the mean velocity; kind "oracle": p(offset) · d).
    Zero outside the kept offsets, before a trial's first go bin, on trials with no go cue, and
    outside these trials."""
    prediction = np.zeros((n_bins, 2), dtype=np.float32)
    for trial_id in trial_ids:
        for reach in table[trial_id]["reaches"]:
            for b in reach["bins"]:
                offset = int(b - reach["go_bin"])
                if offset not in template:
                    continue
                if kind == "speed":
                    prediction[b] = template[offset]
                else:
                    prediction[b] = template[offset] * reach["d"]
    return prediction


def trial_ids_in(session, mask):
    ids = []
    for trial_id in np.unique(session["trial_ids"][mask]):
        ids.append(int(trial_id))
    return sorted(ids)


# ----------------------------------------------------------------------------- one session
def fit_linear_model(name, settings, features, velocity, train, session, held_out=None):
    s = settings[name]
    if name == "Wiener":
        return WienerDecoder(n_lags=int(s["n_lags"]), alpha=float(s["alpha"])).fit(features, velocity, train, held_out)
    return KalmanDecoder(state="pva", lag=int(s["lag"]), q_scale=float(s["q_scale"]), r_shrink=float(s["r_shrink"])).fit(
        features, velocity, train, position=session["position"], bin_size=session["bin_size"], held_out=held_out)


def first_seeds(seeds, quick):
    """The seeds to use: all of them, or only the first in a quick plumbing check."""
    if quick:
        return seeds[:1]
    return seeds


def rounded(values):
    """{str(key): value rounded to 4 places}, sorted by key, for a JSON note."""
    out = {}
    for key in sorted(values):
        out[str(key)] = round(float(values[key]), 4)
    return out


def trial_bins(session, ids, mask):
    """One index array per trial id: the trial's bins inside mask."""
    out = []
    for trial_id in ids:
        out.append(np.flatnonzero((session["trial_ids"] == trial_id) & mask))
    return out


def deep_floor_met(clean):
    """Item 15's testability floor on the clean test R² (seed means)."""
    for label in LINEAR:
        if clean[label] < replication.LINEAR_FLOOR:
            return False
    for label in PLAIN + DROPOUT:
        if clean[label] < replication.DEEP_FLOOR:
            return False
    return True


def h1_parts(clean_cmp, kept):
    """H1's three parts (the frozen rule's comparisons), here descriptive."""
    accuracy = True
    for c in clean_cmp:
        if not c["difference"] > c["threshold"]:
            accuracy = False
    plain = True
    for d in h1.H1_PLAIN:
        if not kept[d]["difference"] < -kept[d]["threshold"]:
            plain = False
    dropout = True
    for d in h1.H1_DROPOUT:
        if not kept[d]["difference"] > -kept[d]["threshold"]:
            dropout = False
    return {"accuracy": accuracy, "plain_more_fragile": plain, "dropout_not_more_fragile": dropout}


def deep_beats_linear_every_fold(per_fold):
    for r2 in per_fold:
        if not min(r2["GRU"], r2["Transformer"]) > max(r2["Wiener"], r2["Kalman"]):
            return False
    return True


def run_session(day, drop_units, variant, rows, settings, quick):
    t0 = time.time()
    session = get_session(session_path(day))
    name = session["session"]
    velocity = session["velocity"]
    speed = np.linalg.norm(velocity, axis=1)
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    keep[drop_units] = False
    features = causal_gaussian_smooth(session["spikes"][:, keep], h1.SMOOTH_SD_BINS)
    if quick:
        models_dir = QUICK_DIR / "models"
    else:
        models_dir = h1.MODELS
    tag = f"RT {day} ({variant})"
    condition = "clean_" + variant.split(" (")[0].replace(" ", "_")

    def add(quantity, value, note=""):
        rows.append({"session": f"ses-RT-{day}", "variant": variant, "quantity": quantity, "value": value, "note": note})

    if drop_units:
        add("units", int(keep.sum()), f"dropped for rule 13: {drop_units}")
    else:
        add("units", int(keep.sum()))
    # 1. Selection (main variant only; the without-duplicates variant reuses the settings).
    if settings is None:
        settings = {}
        for linear_name in LINEAR:
            _, setting, val_r2 = per_area.fit_linear(linear_name, features, velocity, train, val, session)
            settings[linear_name] = {}
            for key, value in setting.items():
                settings[linear_name][key] = float(value)
            add(f"selection {linear_name}", float(val_r2), json.dumps(settings[linear_name]))
        for kind, grid in [("GRU", replication.GRU_GRID), ("Transformer", replication.TRANSFORMER_GRID)]:
            if quick:
                grid = grid[:1]
            size, scores = replication.select_size(kind, grid, features, velocity, train, val, session, keep,
                                                   models_dir, quick)
            settings[kind] = size
            add(f"selection {kind}", size, "val R² " + json.dumps(rounded(scores)))
        print(f"  {tag}: settings {settings} ({time.time() - t0:.0f} s)")

    # 2. Models.
    plain_seeds = first_seeds(PLAIN_SEEDS, quick)
    dropout_seeds = first_seeds(DROPOUT_SEEDS, quick)
    models = {}
    seeds_of = {}
    for linear_name in LINEAR:
        models[(linear_name, 0)] = fit_linear_model(linear_name, settings, features, velocity, train, session)
        seeds_of[linear_name] = [0]
    for kind in PLAIN:
        for label, dropout, seeds in [(kind, 0.0, plain_seeds), (kind + "+dropout", h1.TRAIN_DROPOUT, dropout_seeds)]:
            seeds_of[label] = list(seeds)
            for s in seeds:
                models[(label, s)] = replication.deep_model(kind, settings[kind], s, dropout, features, velocity, train,
                                                            val, session, keep, models_dir, quick)
    print(f"  {tag}: {len(models)} models ready ({time.time() - t0:.0f} s)")

    # 3. Baselines (training reaches only).
    table = reach_table(session)
    train_ids = trial_ids_in(session, train)
    test_ids = trial_ids_in(session, test)
    speed_template = build_speed_template(velocity, table, train_ids)
    oracle_profile = build_oracle_profile(velocity, table, train_ids)
    predictions = {}
    for key, model in models.items():
        predictions[key] = model.predict(features)
    predictions[(SPEED, 0)] = predict_template("speed", speed_template, table, test_ids, len(velocity))
    predictions[(ORACLE, 0)] = predict_template("oracle", oracle_profile, table, test_ids, len(velocity))
    predictions[(ZERO, 0)] = np.zeros_like(velocity)
    for label in [SPEED, ORACLE, ZERO]:
        seeds_of[label] = [0]
    go_ids = []
    for trial_id in test_ids:
        if table[trial_id]["reaches"]:
            go_ids.append(trial_id)
    n_train_reaches = 0
    for trial_id in train_ids:
        n_train_reaches += len(table[trial_id]["reaches"])
    add("test trials", len(test_ids), f"{len(test_ids) - len(go_ids)} without go-cue times (templates predict 0 there)")
    add("template offsets", len(speed_template), f"oracle offsets {len(oracle_profile)}; training reaches {n_train_reaches}")

    # 4. Test block: R² with trial CIs, and the paired margins.
    subsets = {"all test trials": test_ids, "test trials with go cues": go_ids}
    clean = {}
    for subset_name, ids in subsets.items():
        counts = bootstrap.resample_counts(len(ids), bootstrap.N_RESAMPLES)
        all_bins = trial_bins(session, ids, test)
        moving_bins = trial_bins(session, ids, test & (speed > MOVING))
        stats = {}
        moving_stats = {}
        for label in DECODERS + [SPEED, ORACLE, ZERO]:
            stats[label] = []
            moving_stats[label] = []
            for s in seeds_of[label]:
                stats[label].append(bootstrap.trial_stats(velocity, predictions[(label, s)], all_bins))
                moving_stats[label].append(bootstrap.trial_stats(velocity, predictions[(label, s)], moving_bins))
        for label in DECODERS + [SPEED, ORACLE, ZERO]:
            point, (low, high) = bootstrap.interval(stats[label], counts)
            if subset_name == "all test trials":
                clean[label] = point
            add(f"test R² {label} [{subset_name}]", point, f"[{low:.3f}, {high:.3f}] ({len(ids)} trials; seeds {seeds_of[label]})")
            point, (low, high) = bootstrap.interval(moving_stats[label], counts)
            add(f"test R² > 10 cm/s {label} [{subset_name}]", point, f"[{low:.3f}, {high:.3f}]")
        for label in DECODERS:
            point, (low, high) = bootstrap.paired_difference(stats[label], stats[SPEED], counts)
            add(f"margin over task structure (iii) {label} [{subset_name}]", point, f"[{low:.3f}, {high:.3f}]")
            add(f"beats task structure {label} [{subset_name}]", str(low > 0), "paired 95% CI above 0")
            point, (low, high) = bootstrap.paired_difference(stats[label], stats[ORACLE], counts)
            add(f"oracle margin (i; uses the reach endpoint) {label} [{subset_name}]", point, f"[{low:.3f}, {high:.3f}]")
    for (label, s), model in models.items():
        log_result({"experiment": "random_target", "session": name, "decoder": label, "condition": condition,
                    "seed": s, "split": "test", **metrics(velocity[test], predictions[(label, s)][test]),
                    "params": json.dumps({"settings": settings, "n_units": int(keep.sum())})})
    for label in [SPEED, ORACLE]:
        log_result({"experiment": "random_target", "session": name, "decoder": label, "condition": condition,
                    "seed": 0, "split": "test", **metrics(velocity[test], predictions[(label, 0)][test]),
                    "params": json.dumps({"min_coverage": MIN_COVERAGE, "min_distance_cm": MIN_DISTANCE_CM})})
    print(f"  {tag}: test block scored ({time.time() - t0:.0f} s)")

    # 5. Testability floor.
    testable = deep_floor_met(clean)
    if testable:
        add("testability floor", "True", "linear >= 0.20 and every deep >= 0.30 clean test R² (seed mean)")
    else:
        add("testability floor", "False", "linear >= 0.20 and every deep >= 0.30 clean test R² (seed mean); "
            "not testable: decoding too weak")
        return settings

    # 6. RT robustness (H1's design, seeds 1-3; descriptive).
    robustness_seeds = first_seeds(ROBUSTNESS_SEEDS, quick)
    n_units = features.shape[1]
    rng = np.random.default_rng(h1.DRAW_SEED)
    all_draws = {}
    for p in h1.LOSS_FRACS:                       # every fraction drawn, in order, as channel_loss_random draws them
        all_draws[p] = []
        for _ in range(h1.N_DRAWS):
            all_draws[p].append(rng.choice(n_units, size=int(round(p * n_units)), replace=False))
    draws = all_draws[h1.H1_LOSS_FRAC]
    s0 = max(0, np.flatnonzero(test)[0] - h1.WARMUP_BINS)
    Xs, ts = features[s0:], test[s0:]
    draw_rows = []
    for (label, s), model in models.items():
        if label not in LINEAR and s not in robustness_seeds:
            continue
        draw_rows.append({"decoder": label, "seed": s, "mode": "zeroed", "loss_frac": 0.0, "draw": 0,
                          "r2": metrics(velocity[test], model.predict(Xs, rows=ts))["r2"]})
        for k, units in enumerate(draws):
            Xd = Xs.copy()
            Xd[:, units] = 0.0
            draw_rows.append({"decoder": label, "seed": s, "mode": "zeroed", "loss_frac": h1.H1_LOSS_FRAC, "draw": k,
                              "r2": metrics(velocity[test], model.predict(Xd, rows=ts))["r2"]})
    clean_cmp = h1.compare_clean_accuracy(draw_rows)
    kept = {}
    for c in h1.compare_with_reference(draw_rows, h1.H1_MODE, "kept"):
        kept[c["decoder"]] = c
    for label in DECODERS:
        per_seed = h1.measure_per_draw(draw_rows, label, "zeroed", "kept")
        seed_means = []
        for values in per_seed.values():
            seed_means.append(values.mean())
        add(f"robustness kept fraction {label}", float(np.mean(seed_means)),
            f"seeds {sorted(per_seed)}, {h1.N_DRAWS} draws, 50% zeroed")
    parts = h1_parts(clean_cmp, kept)
    for c in clean_cmp:
        add(f"robustness clean R² {c['decoder']} - Kalman", c["difference"], f"2·SE {c['threshold']:.4f}")
    for d, c in kept.items():
        add(f"robustness kept fraction {d} - Kalman", c["difference"], f"2·SE {c['threshold']:.4f}")
    all_parts = parts["accuracy"] and parts["plain_more_fragile"] and parts["dropout_not_more_fragile"]
    add("robustness: H1's three parts (descriptive)", str(all_parts), json.dumps(parts))
    print(f"  {tag}: robustness parts {parts} ({time.time() - t0:.0f} s)")

    # 7. Ranking under blocked CV.
    per_fold = []
    for fold in folds_module.make_folds(session["trial_ids"]):
        fk = active_units(session["spikes"], fold.train, session["bin_size"], h1.MIN_RATE_HZ)
        fk[drop_units] = False
        ff = causal_gaussian_smooth(session["spikes"][:, fk], h1.SMOOTH_SD_BINS)
        r2 = {}
        for linear_name in LINEAR:
            fresh = fit_linear_model(linear_name, settings, ff, velocity, fold.train, session, fold.held_out)
            r2[linear_name] = metrics(velocity[fold.test], fresh.predict(ff)[fold.test])["r2"]
        for kind in PLAIN:
            values = []
            for s in first_seeds(CV_SEEDS, quick):
                model = replication.deep_model(kind, settings[kind], s, 0.0, ff, velocity, fold.train, fold.val, session,
                                               fk, models_dir, quick, fold.excluded)
                values.append(metrics(velocity[fold.test], model.predict(ff)[fold.test])["r2"])
            r2[kind] = float(np.mean(values))
        per_fold.append(r2)
        add(f"blocked CV fold {fold.k} R²", "", json.dumps(rounded(r2)))
        if quick:
            break
    holds = deep_beats_linear_every_fold(per_fold)
    add("ranking: deep > linear in every fold", str(holds), f"{len(per_fold)} folds")
    print(f"  {tag}: ranking {holds} ({time.time() - t0:.0f} s)")
    return settings


def count_true(rows, quantity):
    k = 0
    for r in rows:
        if r["quantity"] == quantity and r["value"] == "True":
            k += 1
    return k


def summary_lines(rows):
    """'k of n' per decoder and variant (descriptive)."""
    lines = []
    for variant in ["all units", "without duplicates (rule 13)"]:
        vrows = []
        sessions = set()
        for r in rows:
            if r["variant"] == variant:
                vrows.append(r)
                sessions.add(r["session"])
        n_testable = count_true(vrows, "testability floor")
        for subset in ["all test trials", "test trials with go cues"]:
            for label in DECODERS:
                k = count_true(vrows, f"beats task structure {label} [{subset}]")
                lines.append(f"[{variant}] {label} beats task structure (iii) [{subset}]: {k} of {len(sessions)} sessions")
        for q in ["ranking: deep > linear in every fold", "robustness: H1's three parts (descriptive)"]:
            lines.append(f"[{variant}] {q}: {count_true(vrows, q)} of {n_testable} testable sessions (of {len(sessions)})")
    return lines


def duplicate_pairs(synchrony, day):
    pairs = []
    for p in synchrony[f"ses-RT-{day}"]["flagged_pairs"]:
        if p["flag"] == "duplicate":
            pairs.append(p["units"])
    return pairs


def main(quick):
    synchrony = json.loads(SYNCHRONY.read_text())
    rows = []
    if quick:
        days = RT_SESSIONS[2:3]
        out = quick_path(OUT_CSV)
    else:
        days = RT_SESSIONS
        out = OUT_CSV
    for day in days:
        session = get_session(session_path(day))
        train = split_trials(session["trial_ids"])[0]
        rates = session["spikes"][train].mean(0) / session["bin_size"]
        settings = run_session(day, [], "all units", rows, None, quick)
        drop = replication.cluster_drop(duplicate_pairs(synchrony, day), rates)
        if not drop:
            print(f"  RT {day}: no duplicate pairs; the rule-13 line equals the main line (cached models reused)")
        run_session(day, drop, "without duplicates (rule 13)", rows, settings, quick)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for line in summary_lines(rows):
        print(f"  {verdict_prefix()}DESCRIPTIVE {line}")
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="plumbing check: 1 session, tiny settings, scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true", help="run on a dirty tree (quick checks only)")
    args = parser.parse_args()
    start_run([str(OUT_CSV.relative_to(ROOT))], allow_dirty=args.allow_dirty, quick=args.quick)
    main(args.quick)
