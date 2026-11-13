"""FALCON M2 arm (d): final models, local minival and export (spec docs/specs/falcon-m2-v3.md).

Reads the ladder's outcome (results/falcon_m2_ladder.json, "arm_d": ensemble, n0, joint base) and builds arm (d) on
all files, all channels:
  members   seeds 1-10 if the ensemble is part of (d), else seed 1 (the submitted seed, as arms a-c).
  joint     joint base: a base GRU on the 7 held-in and 6 held-out calibration files, each day's inputs z-scored with
            that day's statistics (its calibration files' eval-mask bins), then fine-tuned per held-out day on that
            day's calibration files (z-scored; arm (c)'s lr and split). Held-in tags use the joint base with their
            own day's statistics.
  no joint  arm (c)'s models: the held-in base and its per-day fine-tunes (seed s). Held-in tags use the base.
  n0        the ladder's normalization (None: static).
Then: the official local minival (FalconEvaluator; held-in tags) with the streaming M2EnsembleDecoder, checked
against the offline prediction to 1e-6; the held-out path checked the same way, streaming vs offline, on every
held-out calibration file; and the export (state_dicts + JSON, plan.json with the tag map, a manifest).

Outputs: results/falcon_m2_arm_d.json; rows in results/falcon_m2_local.csv (stage "arm_d"); the export under
scratch/falcon_m2/exports/arm_d (gitignored; its manifest's sha256 values are in the JSON).
Usage:  python experiments/falcon_m2_arm_d.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "falcon"))
import common                              # noqa: E402
import falcon_m2 as fm                     # noqa: E402
import falcon_m2_lib as lib                # noqa: E402
import model_cache                         # noqa: E402

ARM_D_JSON = REPO / "results" / "falcon_m2_arm_d.json"
LADDER_JSON = REPO / "results" / "falcon_m2_ladder.json"
EXPORT_DIR = REPO / "scratch" / "falcon_m2" / "exports" / "arm_d"
TOL = 1e-6


def joint_models(held_in, held_out, keep, hidden, lr, seed):
    """Joint base on all 13 calibration files (per-day z-scored) and its fine-tunes per held-out day."""
    n = len(keep)
    cols = np.arange(n)
    stats = {}
    z_recs = []
    for group in (fm.by_day(held_in), fm.by_day(held_out)):
        for day in sorted(group):
            mu, sd = lib.day_stats(group[day], keep)
            stats[day] = (mu, sd)
            for rec in group[day]:
                z_recs.append(lib.per_day_zscored(rec, keep, mu, sd))
    segments = lib.train_val_segments(z_recs, lib.BASE_TRAIN_FRAC)
    X, y, tr, va, ex, _ = lib.stack(segments, cols)
    decoder = fm.gru(hidden, seed)
    spec = fm.input_spec(z_recs, "all", "joint-base")
    spec["per_day_zscore"] = True
    config = model_cache.cache_config(decoder, spec, lib.TARGET_SPEC, fm.session_dir("heldin-heldout-joint"), keep,
                                      tr, va, excluded=ex)

    def fit_base():
        return decoder.fit(X, y, tr, va, ex)
    jb, _, _ = model_cache.get_or_train(f"GRUjoint_h{decoder.hidden}", config, fit_base, fm.models_dir())
    jb_key = model_cache.cache_key(config)
    day_models = {}
    by_out = fm.by_day(held_out)
    for day in lib.HELD_OUT_DAYS:
        mu, sd = stats[day]
        zs = []
        for rec in by_out[day]:
            zs.append(lib.per_day_zscored(rec, keep, mu, sd))
        segs = lib.train_val_segments(zs, lib.FT_TRAIN_FRAC)
        X, y, tr, va, ex, _ = lib.stack(segs, cols)
        ftd = lib.FineTunedGRU(jb, jb_key, lr, seed)
        spec = fm.input_spec(zs, "all", "joint-fine-tune")
        spec["per_day_zscore"] = True
        config = model_cache.cache_config(ftd, spec, lib.TARGET_SPEC, fm.session_dir(f"day-{day}"), keep, tr, va,
                                          excluded=ex)

        def fit_ft():
            return ftd.fit(X, y, tr, va, ex)
        ft, _, _ = model_cache.get_or_train(f"GRUjointft_h{jb.hidden}", config, fit_ft, fm.models_dir())
        day_models[day] = ft
    return jb, day_models, stats


def arm_c_models(held_in, held_out, hidden, lr, seed):
    base, key, _ = fm.base_model(held_in, hidden, seed, "all", "heldin-all")
    by_out = fm.by_day(held_out)
    day_models = {}
    for day in lib.HELD_OUT_DAYS:
        ft, _, _ = fm.fine_tuned(base, key, by_out[day], lr, seed, "all", f"day-{day}")
        day_models[day] = ft
    return base, day_models


def build_plan(state, hidden, lr):
    held_in = fm.load_split("held_in_calib")
    held_out = fm.load_split("held_out_calib")
    keep = fm.keep_for("all")
    seeds = [lib.SUBMIT_SEED]
    if state["ensemble"]:
        seeds = lib.ENSEMBLE_SEEDS
    n0 = state["n0"]
    if n0 == "no update":
        n0 = None
    tags = {}
    names = {}
    for seed in seeds:
        if state["joint_base"]:
            base, day_models, stats = joint_models(held_in, held_out, keep, hidden, lr, seed)
        else:
            base, day_models = arm_c_models(held_in, held_out, hidden, lr, seed)
            stats = None
        for rec in held_in:
            entry = tags.setdefault(rec["tag"], {"models": [], "mu": None, "sd": None, "day": rec["day"]})
            entry["models"].append(base)
            names.setdefault(rec["tag"], []).append(f"base-s{seed}")
            if stats is not None:
                entry["mu"], entry["sd"] = stats[rec["day"]]
        for rec in held_out:
            entry = tags.setdefault(rec["tag"], {"models": [], "mu": None, "sd": None, "day": rec["day"]})
            entry["models"].append(day_models[rec["day"]])
            names.setdefault(rec["tag"], []).append(f"day-{rec['day']}-s{seed}")
            if stats is not None:
                entry["mu"], entry["sd"] = stats[rec["day"]]
        fm.progress(f"arm d: seed {seed} models ready")
    return {"tags": tags, "n0": n0, "keep": keep}, names, held_in, held_out


def offline(plan, rec):
    """The ladder's offline path for one file: per-day z (if any), each member static or seeded-online, averaged."""
    entry = plan["tags"][rec["tag"]]
    X = rec["X"][:, plan["keep"]]
    if entry["mu"] is not None:
        X = lib.per_day_zscored(rec, plan["keep"], entry["mu"], entry["sd"])["X"]
    total = None
    for model in entry["models"]:
        Xi = X
        if plan["n0"] is not None:
            Xi = lib.online_normalized(X, model, plan["n0"])
        p = model.predict(Xi).astype(np.float64)
        if total is None:
            total = p
        else:
            total = total + p
    return total / len(entry["models"])


def stream(plan, rec):
    import decode_m2

    class Tag:
        def hash_dataset(self, stem):
            return stem
    dec = decode_m2.M2EnsembleDecoder(Tag(), plan)
    dec.reset([rec["tag"]])
    out = np.zeros((len(rec["counts"]), 2), dtype=np.float64)
    for t in range(len(rec["counts"])):
        out[t] = dec.predict(rec["counts"][t:t + 1])[0]
    return out


def official_minival(plan):
    from falcon_challenge.evaluator import FalconEvaluator
    import decode_m2
    fm.SCRATCH.mkdir(parents=True, exist_ok=True)
    os.environ["EVAL_DATA_PATH"] = str(lib.DATA_ROOT)
    os.environ["PREDICTION_PATH_LOCAL"] = str(fm.SCRATCH / "arm_d_minival_prediction.pkl")
    os.environ["GT_PATH"] = str(fm.SCRATCH / "arm_d_minival_gt.pkl")
    dec = decode_m2.M2EnsembleDecoder(lib.task_config(), plan)
    result = FalconEvaluator(eval_remote=False, split="m2", dataloader_workers=0).evaluate(dec, phase="minival")
    metrics = result["result"][0]["minival_split_m2"]
    if len(dec.tags_seen) != 7:
        raise RuntimeError(f"minival predicted {len(dec.tags_seen)} files, expected 7")
    return metrics


def export(plan, names):
    import export_m2
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    written = {}
    tag_map = {}
    for tag in plan["tags"]:
        entry = plan["tags"][tag]
        tag_map[tag] = {"models": names[tag], "day": entry["day"], "mu": None, "sd": None}
        if entry["mu"] is not None:
            tag_map[tag]["mu"] = np.asarray(entry["mu"], dtype=np.float64).tolist()
            tag_map[tag]["sd"] = np.asarray(entry["sd"], dtype=np.float64).tolist()
        for model, name in zip(entry["models"], names[tag]):
            if name not in written:
                export_m2.write_model(model, EXPORT_DIR, name)
                written[name] = True
    n0 = plan["n0"]
    (EXPORT_DIR / "plan.json").write_text(json.dumps({"n0": n0, "keep": np.asarray(plan["keep"]).tolist(),
                                                      "tags": tag_map}, indent=1) + "\n")
    return export_m2.write_manifest(EXPORT_DIR, 2 * len(written) + 1)


def main():
    fm.QUICK["on"] = False
    common.start_run([fm.LOCAL_CSV, ARM_D_JSON])
    fm.progress(f"arm d start (commit {common._git_commit()})")
    ladder = json.loads(LADDER_JSON.read_text())
    selection = json.loads(fm.SELECTION_JSON.read_text())
    hidden, lr = selection["hidden"]["choice"], selection["lr"]["choice"]
    state = ladder["arm_d"]
    plan, names, held_in, held_out = build_plan(state, hidden, lr)
    # streaming = offline, on every minival file (held-in path) and every held-out calibration file
    worst, checked = 0.0, 0
    for rec in fm.load_split("minival") + held_out:
        diff = float(np.abs(stream(plan, rec) - offline(plan, rec)).max())
        worst = max(worst, diff)
        if diff > TOL:
            raise RuntimeError(f"arm d: streaming differs from offline on {rec['tag']} by {diff}")
        checked = checked + 1
    if checked != 13:
        raise RuntimeError(f"stream check covered {checked} files, expected 13")
    fm.progress("arm d: streaming = offline on 13 files")
    metrics = official_minival(plan)
    offline_days = {}
    for rec in fm.load_split("minival"):
        y_pred = offline(plan, rec)
        offline_days.setdefault(rec["day"], []).append((rec["y"][rec["eval_mask"]], y_pred[rec["eval_mask"]]))
    off = []
    for day in sorted(offline_days):
        off.append(lib.day_r2(offline_days[day]))
    gap = abs(float(metrics["Held In R2 Mean"]) - float(np.mean(off)))
    if gap > TOL:
        raise RuntimeError(f"arm d: evaluator minival differs from offline by {gap}")
    manifest = export(plan, names)
    out = {"spec": "docs/specs/falcon-m2-v3.md (sha256 15237b73b670)", "commit": common._git_commit(),
           "state": state, "members_per_tag": len(next(iter(plan["tags"].values()))["models"]),
           "stream_vs_offline_max_abs": worst, "stream_files_checked": checked,
           "minival": {"held_in_r2_mean": float(metrics["Held In R2 Mean"]),
                       "held_in_r2_std": float(metrics["Held In R2 Std."]),
                       "normalized_latency": float(metrics["Normalized Latency"]),
                       "offline_r2_mean": float(np.mean(off))},
           "export": {"dir": str(EXPORT_DIR.relative_to(REPO)), "manifest_sha256": manifest}}
    fm.write_json(ARM_D_JSON, out)
    fm.log_row({"stage": "arm_d", "variant": "all", "arm": "d", "hidden": hidden, "lr": lr, "seed": "",
                "scope": "official local minival (Held In R2 Mean)", "day": "",
                "r2": out["minival"]["held_in_r2_mean"], "n_bins": "", "epochs": "", "val_r2": "", "model_key": ""})
    fm.progress("arm d done")


if __name__ == "__main__":
    main()
