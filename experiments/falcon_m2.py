"""FALCON M2, local stages of docs/specs/falcon-m2-v1.md (frozen 2026-11-12, sha256 204f36f59e6a).

No Docker build and no submission happens here. Stages, run in this order, each committed before the next:
  check     inputs: sha256 of the 20 DANDI files (20 of 20), tags (7 held-in, 6 held-out, 7 minival) and days;
            rule 13 reads checks/unit_synchrony_falcon_m2.json (run checks/unit_synchrony_falcon_m2.py first).
  select    GRU hidden size: leave-one-held-in-day-out CV, seed 0 (frozen rule 9), grid {128, 256, 512},
            tie within 0.01 to the smaller size, frozen rule 10 at the edges. Score: each left-out day's files,
            pooled variance-weighted R², averaged over the 4 days.
  ftselect  arm (c)'s fine-tuning lr: in the same folds, the fold's seed-0 base GRU (selected size) is fine-tuned
            on the first 10% of each left-out-day file and scored on the remaining 90%; grid {1e-4, 3e-4, 1e-3},
            same tie rule, frozen rule 10 at the edges (the standing rule; steps along LR_LADDER).
  cv        seeds 1-5 in the 4 folds at the selected settings: arms (a), (b), (c) on the simulated held-out days
            (seed spread, local only), and the secondary analysis (paired block bootstrap of b - a and c - b).
            Repeated without duplicate channels if rule 13's check found any.
  final     seeds 1-5 on all 7 held-in files; arm (c)'s 4 day models (seed 1) fine-tuned on the held-out
            calibration files; official local minival (FalconEvaluator) for each arm and seed, with the offline
            prediction of the same files as a check of the streaming decoder.

Usage:  python experiments/falcon_m2.py STAGE [--quick]
--quick: one fold, one seed, hidden 16, 2 epochs, 20 bootstrap resamples; every output under scratch/quick.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "checks"))
sys.path.insert(0, str(REPO / "falcon"))
import common                              # noqa: E402
import falcon_m2_lib as lib                # noqa: E402
import model_cache                         # noqa: E402
from decoders.rnn import GRUDecoder        # noqa: E402

MODELS = REPO / "models"
MANIFEST = REPO / "checks" / "falcon_m2.sha256"
INPUTS_JSON = REPO / "checks" / "falcon_m2_inputs.json"
SYNCHRONY_JSON = REPO / "checks" / "unit_synchrony_falcon_m2.json"
SELECTION_JSON = REPO / "results" / "falcon_m2_selection.json"
LOCAL_CSV = REPO / "results" / "falcon_m2_local.csv"
CV_JSON = REPO / "results" / "falcon_m2_cv.json"
MINIVAL_JSON = REPO / "results" / "falcon_m2_minival.json"
SCRATCH = REPO / "scratch" / "falcon_m2"
SAMPLE_RIDGE_MINIVAL = 0.092          # the spec's stop line (sample ridge, local minival, 33c2db7)
CSV_FIELDS = ["timestamp", "commit", "stage", "variant", "arm", "hidden", "lr", "seed", "scope", "day",
              "r2", "n_bins", "epochs", "val_r2", "model_key"]

QUICK = {"on": False}


def out_path(path):
    if QUICK["on"]:
        return common.quick_path(path)
    return path


def progress(text):
    print(f"PROGRESS {time.strftime('%H:%M:%S')} {text}", flush=True)


def write_json(path, payload):
    path = out_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_json(path):
    return json.loads(out_path(path).read_text())


def log_row(row):
    path = out_path(LOCAL_CSV)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    full = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": common._git_commit()}
    for key in row:
        full[key] = row[key]
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="raise")
        if new:
            writer.writeheader()
        writer.writerow(full)


# ------------------------------------------------------------------ data

def load_split(split):
    records = []
    for path in lib.list_files(split):
        records.append(lib.load_file(path))
    return records


def by_day(records):
    out = {}
    for rec in records:
        if rec["day"] not in out:
            out[rec["day"]] = []
        out[rec["day"]].append(rec)
    return out


def keep_for(variant):
    """Channel indices for a variant: all 96, or rule 13's survivors."""
    if variant == "all":
        return np.arange(96)
    record = json.loads(out_path(SYNCHRONY_JSON).read_text())
    dropped = set(record["dropped_channels"])
    keep = []
    for ch in range(96):
        if ch not in dropped:
            keep.append(ch)
    return np.asarray(keep)


def variants():
    record = json.loads(out_path(SYNCHRONY_JSON).read_text())
    out = ["all"]
    if len(record["dropped_channels"]) > 0:
        out.append("nodup")
    return out


# ------------------------------------------------------------------ models

def gru(hidden, seed):
    if QUICK["on"]:
        return GRUDecoder(hidden=16, seed=seed, max_epochs=2, patience=1)
    return GRUDecoder(hidden=hidden, seed=seed)


def describe(records):
    out = []
    for rec in records:
        span = rec.get("span")
        if span is None:
            out.append(rec["tag"])
        else:
            out.append(f"{rec['tag']}[{span[0]}:{span[1]}]")
    return out


def session_dir(scope):
    if QUICK["on"]:
        return f"falcon_m2-quick-{scope}"
    return f"falcon_m2-{scope}"


def input_spec(records, variant, role):
    return {"experiment": "falcon_m2", "smooth_sd_bins": lib.SMOOTH_SD_BINS, "files": describe(records),
            "variant": variant, "role": role, "eval_mask_bins": True}


def models_dir():
    if QUICK["on"]:
        return common.QUICK_DIR / "models"
    return MODELS


def base_model(records, hidden, seed, variant, scope):
    """Arm (a)'s GRU on these held-in files: the first 85% of each trains, the last 15% stops early."""
    keep = keep_for(variant)
    segments = lib.train_val_segments(records, lib.BASE_TRAIN_FRAC)
    X, y, train, val, excluded, _ = lib.stack(segments, keep)
    decoder = gru(hidden, seed)
    config = model_cache.cache_config(decoder, input_spec(records, variant, "base"), lib.TARGET_SPEC,
                                      session_dir(scope), keep, train, val, excluded=excluded)

    def fit():
        return decoder.fit(X, y, train, val, excluded)
    model, path, trained = model_cache.get_or_train(f"GRU_h{decoder.hidden}", config, fit, models_dir())
    return model, model_cache.cache_key(config), trained


def fine_tuned(base, base_key, records, lr, seed, variant, scope):
    """Arm (c): base fine-tuned on these calibration parts (first 80% of each trains, last 20% stops early)."""
    keep = keep_for(variant)
    segments = lib.train_val_segments(records, lib.FT_TRAIN_FRAC)
    X, y, train, val, excluded, _ = lib.stack(segments, keep)
    if QUICK["on"]:
        decoder = lib.FineTunedGRU(base, base_key, lr, seed, max_epochs=2, patience=1)
    else:
        decoder = lib.FineTunedGRU(base, base_key, lr, seed)
    config = model_cache.cache_config(decoder, input_spec(records, variant, "fine-tune"), lib.TARGET_SPEC,
                                      session_dir(scope), keep, train, val, excluded=excluded)

    def fit():
        return decoder.fit(X, y, train, val, excluded)
    model, path, trained = model_cache.get_or_train(f"GRUft_h{base.hidden}", config, fit, models_dir())
    return model, model_cache.cache_key(config), trained


def predict_file(model, rec, keep, arm):
    """Eval-mask bins of one file: (y_true, y_pred) for arm (a)/(c) (static input) or (b) (online norm)."""
    X = rec["X"][:, keep]
    if arm == "b":
        X = lib.online_normalized(X, model)
    pred = model.predict(X)
    mask = rec["eval_mask"]
    return rec["y"][mask], pred[mask]


def folds():
    days = lib.HELD_IN_DAYS
    if QUICK["on"]:
        days = days[-1:]
    return days


def seeds():
    if QUICK["on"]:
        return [1]
    return lib.SEEDS


# ------------------------------------------------------------------ stages

def stage_check():
    import verify_checksums
    checked = verify_checksums.verify(MANIFEST, lib.M2_ROOT, 20)
    progress(f"sha256: checked {checked} of 20")
    tags = {}
    for split in lib.EXPECTED_FILES:
        tags[split] = []
        for path in lib.list_files(split):
            tags[split].append(lib.tag_of(path))
        if len(set(tags[split])) != lib.EXPECTED_FILES[split]:
            raise RuntimeError(f"{split}: {len(set(tags[split]))} distinct tags, expected {lib.EXPECTED_FILES[split]}")
    if sorted(tags["minival"]) != sorted(tags["held_in_calib"]):
        raise RuntimeError("minival tags differ from the held-in calibration tags")
    for split, days in (("held_in_calib", lib.HELD_IN_DAYS), ("held_out_calib", lib.HELD_OUT_DAYS)):
        found = set()
        for tag in tags[split]:
            found.add(lib.day_of(tag))
        if sorted(found) != sorted(days):
            raise RuntimeError(f"{split}: days {sorted(found)}, expected {days}")
    if not out_path(SYNCHRONY_JSON).exists():
        raise RuntimeError(f"run checks/unit_synchrony_falcon_m2.py first ({SYNCHRONY_JSON} missing)")
    sync = json.loads(out_path(SYNCHRONY_JSON).read_text())
    counts = {}
    for split in tags:
        counts[split] = len(tags[split])
    payload = {"sha256_checked": checked, "sha256_expected": 20, "tags": tags, "tag_counts": counts,
               "held_in_days": lib.HELD_IN_DAYS, "held_out_days": lib.HELD_OUT_DAYS,
               "rule13_dropped_channels": sync["dropped_channels"], "commit": common._git_commit()}
    write_json(INPUTS_JSON, payload)
    progress(f"tags {counts}; rule 13 drops {len(sync['dropped_channels'])} channels; wrote {INPUTS_JSON.name}")


def fold_records(held_in, day):
    train = []
    for rec in held_in:
        if rec["day"] != day:
            train.append(rec)
    test = []
    for rec in held_in:
        if rec["day"] == day:
            test.append(rec)
    return train, test


def stage_select():
    held_in = load_split("held_in_calib")
    keep = keep_for("all")

    def score(hidden):
        values = []
        for day in folds():
            train, test = fold_records(held_in, day)
            model, key, _ = base_model(train, hidden, lib.SELECTION_SEED, "all", f"cv-out-{day}")
            pairs = []
            for rec in test:
                pairs.append(predict_file(model, rec, keep, "a"))
            r2 = lib.day_r2(pairs)
            values.append(r2)
            log_row({"stage": "select", "variant": "all", "arm": "a", "hidden": hidden, "lr": "",
                     "seed": lib.SELECTION_SEED, "scope": "left-out day (all bins)", "day": day, "r2": r2,
                     "n_bins": sum_bins(pairs), "epochs": model.epochs_run, "val_r2": model.val_r2,
                     "model_key": key})
            progress(f"select hidden {hidden} fold {day} done")
        return float(np.mean(values))
    grid = lib.GRU_GRID
    if QUICK["on"]:
        grid = [16]
    choice, scores = lib.select(score, grid, lib.larger_size, lib.smaller_size)
    record = {"hidden": {"grid": grid, "scores": stringify(scores), "choice": choice,
                         "rule": "best mean CV R2; tie within 0.01 to the smaller; frozen rule 10 at edges",
                         "seed": lib.SELECTION_SEED, "commit": common._git_commit()}}
    write_json(SELECTION_JSON, record)
    progress(f"select done: hidden {choice}")


def stage_ftselect():
    held_in = load_split("held_in_calib")
    keep = keep_for("all")
    record = read_json(SELECTION_JSON)
    hidden = record["hidden"]["choice"]

    def score(lr):
        values = []
        for day in folds():
            train, test = fold_records(held_in, day)
            base, base_key, _ = base_model(train, hidden, lib.SELECTION_SEED, "all", f"cv-out-{day}")
            adapt, evaluate = [], []
            for rec in test:
                first, rest = lib.split_at(rec, lib.ADAPT_FRAC)
                adapt.append(first)
                evaluate.append(rest)
            model, key, _ = fine_tuned(base, base_key, adapt, lr, lib.SELECTION_SEED, "all", f"cv-out-{day}")
            pairs = []
            for rec in evaluate:
                pairs.append(predict_file(model, rec, keep, "c"))
            r2 = lib.day_r2(pairs)
            values.append(r2)
            log_row({"stage": "ftselect", "variant": "all", "arm": "c", "hidden": hidden, "lr": lr,
                     "seed": lib.SELECTION_SEED, "scope": "left-out day, last 90%", "day": day, "r2": r2,
                     "n_bins": sum_bins(pairs), "epochs": model.epochs_run, "val_r2": model.val_r2,
                     "model_key": key})
            progress(f"ftselect lr {lr:g} fold {day} done")
        return float(np.mean(values))
    choice, scores = lib.select(score, lib.LR_GRID, lib.larger_lr, lib.smaller_lr)
    record["lr"] = {"grid": lib.LR_GRID, "scores": stringify(scores), "choice": choice, "hidden": hidden,
                    "rule": "best mean simulated-day R2; tie within 0.01 to the smaller; frozen rule 10 at edges",
                    "seed": lib.SELECTION_SEED, "commit": common._git_commit()}
    write_json(SELECTION_JSON, record)
    progress(f"ftselect done: lr {choice:g}")


def stage_cv():
    held_in = load_split("held_in_calib")
    record = read_json(SELECTION_JSON)
    hidden = record["hidden"]["choice"]
    lr = record["lr"]["choice"]
    results = {"hidden": hidden, "lr": lr, "commit": common._git_commit(), "variants": {}}
    for variant in variants():
        keep = keep_for(variant)
        # per arm, seed and day: list of (y_true, y_pred) per evaluation part
        pairs = {}
        for arm in ("a", "b", "c"):
            pairs[arm] = {}
            for seed in seeds():
                pairs[arm][seed] = {}
        for seed in seeds():
            for day in folds():
                train, test = fold_records(held_in, day)
                base, base_key, _ = base_model(train, hidden, seed, variant, f"cv-out-{day}")
                adapt, evaluate = [], []
                for rec in test:
                    first, rest = lib.split_at(rec, lib.ADAPT_FRAC)
                    adapt.append(first)
                    evaluate.append(rest)
                ft, ft_key, _ = fine_tuned(base, base_key, adapt, lr, seed, variant, f"cv-out-{day}")
                for arm, model, key in (("a", base, base_key), ("b", base, base_key), ("c", ft, ft_key)):
                    arm_pairs = []
                    for rec in evaluate:
                        arm_pairs.append(predict_file(model, rec, keep, arm))
                    pairs[arm][seed][day] = arm_pairs
                    r2 = lib.day_r2(arm_pairs)
                    log_row({"stage": "cv", "variant": variant, "arm": arm, "hidden": hidden, "lr": lr,
                             "seed": seed, "scope": "simulated held-out day, last 90%", "day": day, "r2": r2,
                             "n_bins": sum_bins(arm_pairs), "epochs": model.epochs_run, "val_r2": model.val_r2,
                             "model_key": key})
                progress(f"cv {variant} seed {seed} fold {day} done")
        results["variants"][variant] = {"n_channels": int(len(keep)), "spread": spread(pairs),
                                        "secondary": secondary(pairs)}
        save_pairs(pairs, variant)
    write_json(CV_JSON, results)
    progress("cv done")


def spread(pairs):
    """Per arm: each seed's mean over days of the day R², then the mean, SD (ddof 1) and range over seeds."""
    out = {}
    for arm in pairs:
        per_seed = []
        for seed in sorted(pairs[arm]):
            values = []
            for day in sorted(pairs[arm][seed]):
                values.append(lib.day_r2(pairs[arm][seed][day]))
            per_seed.append(float(np.mean(values)))
        sd = float("nan")
        if len(per_seed) > 1:
            sd = float(np.std(per_seed, ddof=1))
        out[arm] = {"per_seed": per_seed, "mean": float(np.mean(per_seed)), "sd": sd,
                    "min": float(np.min(per_seed)), "max": float(np.max(per_seed))}
    return out


def secondary(pairs):
    """Paired block bootstrap of the steps b - a and c - b over the simulated held-out days (spec, secondary):
    50-bin blocks of each evaluation part, resampled within each day (days fixed), the same draws for every arm
    and seed; day R² from summed block statistics, equal-weight mean over days, then mean over seeds."""
    arms = ["a", "b", "c"]
    seed_list = sorted(pairs["a"])
    day_list = sorted(pairs["a"][seed_list[0]])
    # stats[arm][seed][day]: [n_blocks, 4, 2]
    stats = {}
    for arm in arms:
        stats[arm] = {}
        for seed in seed_list:
            stats[arm][seed] = {}
            for day in day_list:
                blocks = []
                for y_true, y_pred in pairs[arm][seed][day]:
                    blocks.append(lib.block_stats(y_true, y_pred, lib.BOOT_BLOCK))
                stats[arm][seed][day] = np.concatenate(blocks)
    n_blocks = {}
    for day in day_list:
        n_blocks[day] = stats["a"][seed_list[0]][day].shape[0]

    def arm_values(counts):
        values = {}
        for arm in arms:
            per_seed = []
            for seed in seed_list:
                per_day = []
                for day in day_list:
                    summed = np.tensordot(counts[day], stats[arm][seed][day], axes=(0, 0))
                    per_day.append(lib.r2_from_stats(summed))
                per_seed.append(np.mean(per_day))
            values[arm] = float(np.mean(per_seed))
        return values
    ones = {}
    for day in day_list:
        ones[day] = np.ones(n_blocks[day])
    point = arm_values(ones)
    rng = np.random.default_rng(lib.BOOT_SEED)
    n_boot = lib.BOOT_N
    if QUICK["on"]:
        n_boot = 20
    steps = {"b-a": [], "c-b": []}
    for _ in range(n_boot):
        counts = {}
        for day in day_list:
            draw = rng.integers(0, n_blocks[day], n_blocks[day])
            counts[day] = np.bincount(draw, minlength=n_blocks[day]).astype(np.float64)
        values = arm_values(counts)
        steps["b-a"].append(values["b"] - values["a"])
        steps["c-b"].append(values["c"] - values["b"])
    out = {"point": point, "n_boot": n_boot, "block_bins": lib.BOOT_BLOCK, "bootstrap_seed": lib.BOOT_SEED,
           "blocks_per_day": stringify(n_blocks), "steps": {}}
    for name, first, second in (("b-a", "b", "a"), ("c-b", "c", "b")):
        lo, hi = np.percentile(steps[name], [2.5, 97.5])
        out["steps"][name] = {"point": point[first] - point[second], "ci_low": float(lo), "ci_high": float(hi)}
    out["reading"] = reading(out["steps"])
    return out


def reading(steps):
    """The spec's three readings of the secondary analysis (never a verdict)."""
    ba, cb = steps["b-a"], steps["c-b"]
    if ba["point"] <= 0 or cb["point"] <= 0:
        return "different order"
    if ba["point"] >= 0.01 and cb["point"] >= 0.01 and ba["ci_low"] > 0 and cb["ci_low"] > 0:
        return "same order, both steps >= 0.01 with CI lower bounds > 0"
    return "same order, below the meaningful gap or CI includes 0"


def stage_final():
    held_in = load_split("held_in_calib")
    held_out = load_split("held_out_calib")
    minival = load_split("minival")
    record = read_json(SELECTION_JSON)
    hidden = record["hidden"]["choice"]
    lr = record["lr"]["choice"]
    held_in_tags = []
    for rec in minival:
        held_in_tags.append(rec["tag"])
    held_out_tags = []
    for rec in held_out:
        held_out_tags.append(rec["tag"])
    results = {"hidden": hidden, "lr": lr, "commit": common._git_commit(), "runs": [],
               "stop_line_sample_ridge": SAMPLE_RIDGE_MINIVAL}
    for variant in variants():
        keep = keep_for(variant)
        for seed in seeds():
            base, base_key, _ = base_model(held_in, hidden, seed, variant, "heldin-all")
            progress(f"final {variant} base seed {seed} ready")
            arms = ["a", "b"]
            day_models = None
            day_keys = None
            if variant == "all" and seed == lib.SUBMIT_SEED:
                arms = ["a", "b", "c"]
                day_models, day_keys = {}, {}
                held_out_days = by_day(held_out)
                for day in lib.HELD_OUT_DAYS:
                    model, key, _ = fine_tuned(base, base_key, held_out_days[day], lr, seed, variant, f"day-{day}")
                    day_models[day] = model
                    day_keys[day] = key
                    log_row({"stage": "final", "variant": variant, "arm": "c", "hidden": hidden, "lr": lr,
                             "seed": seed, "scope": "held-out day fine-tune (validation)", "day": day,
                             "r2": "", "n_bins": "", "epochs": model.epochs_run, "val_r2": model.val_r2,
                             "model_key": key})
                    progress(f"final day model {day} ready")
            for arm in arms:
                run = run_minival(arm, base, day_models, held_in_tags, held_out_tags, keep, minival)
                run.update({"variant": variant, "seed": seed, "base_key": base_key, "day_keys": day_keys,
                            "below_stop_line": run["held_in_r2_mean"] < SAMPLE_RIDGE_MINIVAL})
                results["runs"].append(run)
                log_row({"stage": "final", "variant": variant, "arm": arm, "hidden": hidden, "lr": lr,
                         "seed": seed, "scope": "official local minival (Held In R2 Mean)", "day": "",
                         "r2": run["held_in_r2_mean"], "n_bins": run["n_bins"], "epochs": base.epochs_run,
                         "val_r2": base.val_r2, "model_key": base_key})
                progress(f"final {variant} arm {arm} seed {seed} minival done")
    write_json(MINIVAL_JSON, results)
    progress("final done")


def run_minival(arm, base, day_models, held_in_tags, held_out_tags, keep, minival):
    """The official local minival (FalconEvaluator, phase minival) of one arm, plus the offline prediction of
    the same 7 files with the same models as a check of the streaming decoder (FALCON's sessions are days:
    evaluator.py pools a day's runs, reduce_key, before r2_score)."""
    from falcon_challenge.evaluator import FalconEvaluator
    import decode_m2
    SCRATCH.mkdir(parents=True, exist_ok=True)
    os.environ["EVAL_DATA_PATH"] = str(lib.DATA_ROOT)
    os.environ["PREDICTION_PATH_LOCAL"] = str(SCRATCH / "minival_prediction.pkl")
    os.environ["GT_PATH"] = str(SCRATCH / "minival_gt.pkl")
    decoder = decode_m2.M2Decoder(lib.task_config(), arm, base, day_models, held_in_tags, held_out_tags, keep)
    evaluator = FalconEvaluator(eval_remote=False, split="m2", dataloader_workers=0)
    result = evaluator.evaluate(decoder, phase="minival")
    metrics = result["result"][0]["minival_split_m2"]
    # guard against the scorer's KeyError masking: every listed file was predicted, once
    if sorted(decoder.tags_seen) != sorted(held_in_tags) or len(decoder.tags_seen) != len(minival):
        raise RuntimeError(f"minival: predicted {len(decoder.tags_seen)} files {sorted(decoder.tags_seen)}, "
                           f"expected the {len(minival)} listed")
    # offline check, scored as FALCON scores: a session is a day (its runs pooled), then mean and SD over days
    day_pairs = {}
    n_bins = 0
    for rec in minival:
        y_true, y_pred = predict_file(base, rec, keep, offline_arm(arm))
        if rec["day"] not in day_pairs:
            day_pairs[rec["day"]] = []
        day_pairs[rec["day"]].append((y_true, y_pred))
        n_bins = n_bins + len(y_true)
    offline = []
    for day in sorted(day_pairs):
        offline.append(lib.day_r2(day_pairs[day]))
    if len(offline) != 4:
        raise RuntimeError(f"minival: {len(offline)} held-in days, expected 4")
    gap = abs(float(metrics["Held In R2 Mean"]) - float(np.mean(offline)))
    if gap > 1e-6:
        raise RuntimeError(f"minival arm {arm}: evaluator R2 {metrics['Held In R2 Mean']} differs from the offline "
                           f"prediction's {np.mean(offline)} by {gap}")
    return {"arm": arm, "held_in_r2_mean": float(metrics["Held In R2 Mean"]),
            "held_in_r2_std": float(metrics["Held In R2 Std."]),
            "normalized_latency": float(metrics["Normalized Latency"]),
            "offline_r2_mean": float(np.mean(offline)), "offline_r2_std": float(np.std(offline)),
            "files": len(minival), "n_bins": n_bins}


def offline_arm(arm):
    """On minival (held-in tags) arm (c) uses arm (a)'s model and input."""
    if arm == "c":
        return "a"
    return arm


# ------------------------------------------------------------------ helpers

def sum_bins(pairs):
    total = 0
    for y_true, _ in pairs:
        total = total + len(y_true)
    return total


def stringify(mapping):
    out = {}
    for key in mapping:
        out[str(key)] = mapping[key]
    return out


def save_pairs(pairs, variant):
    """Eval-part predictions for audit (scratch/, gitignored)."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for arm in pairs:
        for seed in pairs[arm]:
            for day in pairs[arm][seed]:
                index = 0
                for y_true, y_pred in pairs[arm][seed][day]:
                    arrays[f"{arm}_s{seed}_{day}_{index}_true"] = y_true
                    arrays[f"{arm}_s{seed}_{day}_{index}_pred"] = y_pred
                    index = index + 1
    name = f"cv_predictions_{variant}.npz"
    if QUICK["on"]:
        name = "quick_" + name
    np.savez_compressed(SCRATCH / name, **arrays)


STAGES = {"check": stage_check, "select": stage_select, "ftselect": stage_ftselect, "cv": stage_cv,
          "final": stage_final}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=list(STAGES))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    QUICK["on"] = args.quick
    outputs = [LOCAL_CSV, SELECTION_JSON, CV_JSON, MINIVAL_JSON, INPUTS_JSON]
    common.start_run(outputs, allow_dirty=args.quick, quick=args.quick)
    progress(f"stage {args.stage} start (commit {common._git_commit()}, quick {args.quick})")
    STAGES[args.stage]()


if __name__ == "__main__":
    main()
