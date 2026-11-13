"""FALCON M2 arm (d) ladder (spec docs/specs/falcon-m2-v3.md, frozen 2026-11-12, sha256 15237b73b670).

Selection on the simulated held-out days only (v1's secondary setup: each held-in day left out in turn; its files'
first 10% adapt, the rest is scored). No minival, no test data.

  start      arm (c) as in `cv`: per fold, the base GRU (other 3 days) fine-tuned on the adaptation parts; scored as
             the mean over seeds 1-5 of each seed's R² (mean over the 4 days of the pooled day R²).
  step 1     + 10-seed output ensemble (seeds 1-10; outputs averaged per bin), scored as one ensemble.
  step 2     + online normalization seeded from the day's calibration statistics, n0 in {250, 1250, no update}:
             the running mean/SD start from the fine-tuned model's own z-score statistics (which it took from the
             day's calibration data, the adaptation part's training bins) at weight n0 and update causally as in
             arm (b); "no update" is static z-scoring with them, i.e. the current state. The n0 with the best mean
             R² is chosen; ties within 0.01 go to less adaptation (no update, then 1250, then 250).
  step 3     + joint base: the base GRU is trained on the other 3 days' files plus the left-out day's adaptation
             parts (the stand-in for the held-out calibration files), each day's inputs z-scored with that day's
             own statistics (its eval-mask bins; the left-out day's from its adaptation parts); then fine-tuned on
             the adaptation parts as arm (c) (lr and split unchanged); evaluation parts z-scored with the
             adaptation statistics.
  rule       each step is tried on the current state and stays only if its mean gain is >= 0.01 and the paired
             block bootstrap's 95% lower bound is > 0 (50-bin blocks within each day, days fixed, 2,000 draws, seed
             0, the same draws for both states). A failed step leaves the state unchanged.
  fallback   if no step is kept, arm (d) is the 10-seed ensemble of arm (c).
  rule 13    the same path (the all-channel decisions) is scored without the duplicate channels, a local line beside
             each step; it decides nothing.

Outputs: results/falcon_m2_ladder.json (every step: candidates, gains, CIs, kept or not; the final state; the
models trained), rows in results/falcon_m2_local.csv (stage "ladder").
Usage:  python experiments/falcon_m2_ladder.py [--quick]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
import common                              # noqa: E402
import falcon_m2 as fm                     # noqa: E402
import falcon_m2_lib as lib                # noqa: E402
import model_cache                         # noqa: E402

LADDER_JSON = REPO / "results" / "falcon_m2_ladder.json"


def seeds_single():
    if fm.QUICK["on"]:
        return [1]
    return lib.SEEDS


def seeds_ensemble():
    if fm.QUICK["on"]:
        return [1, 2]
    return lib.ENSEMBLE_SEEDS


def n_boot():
    if fm.QUICK["on"]:
        return 20
    return lib.BOOT_N


class Ladder:
    def __init__(self, variant, hidden, lr):
        self.variant, self.hidden, self.lr = variant, hidden, lr
        self.keep = fm.keep_for(variant)
        self.held_in = fm.load_split("held_in_calib")
        self.cache = {}
        self.trained = {"base": [], "fine_tune": [], "joint_base": [], "joint_fine_tune": []}
        self.parts = {}
        for day in fm.folds():
            train, test = fm.fold_records(self.held_in, day)
            adapt, evaluate = [], []
            for rec in test:
                first, rest = lib.split_at(rec, lib.ADAPT_FRAC)
                adapt.append(first)
                evaluate.append(rest)
            self.parts[day] = (train, adapt, evaluate)

    # ---------------------------------------------------------------- models
    def arm_c(self, seed, day):
        train, adapt, evaluate = self.parts[day]
        base, base_key, trained = fm.base_model(train, self.hidden, seed, self.variant, f"cv-out-{day}")
        self.note("base", trained, base_key)
        ft, ft_key, trained = fm.fine_tuned(base, base_key, adapt, self.lr, seed, self.variant, f"cv-out-{day}")
        self.note("fine_tune", trained, ft_key)
        inputs = []
        for rec in evaluate:
            inputs.append(rec["X"][:, self.keep])
        return ft, inputs

    def joint(self, seed, day):
        train, adapt, evaluate = self.parts[day]
        n = len(self.keep)
        all_cols = np.arange(n)
        z_train = []
        by_day = fm.by_day(train)
        for d in sorted(by_day):
            mu, sd = lib.day_stats(by_day[d], self.keep)
            for rec in by_day[d]:
                z_train.append(lib.per_day_zscored(rec, self.keep, mu, sd))
        mu, sd = lib.day_stats(adapt, self.keep)
        z_adapt = []
        for rec in adapt:
            z_adapt.append(lib.per_day_zscored(rec, self.keep, mu, sd))
        jb_records = z_train + z_adapt
        segments = lib.train_val_segments(jb_records, lib.BASE_TRAIN_FRAC)
        X, y, tr, va, ex, _ = lib.stack(segments, all_cols)
        decoder = fm.gru(self.hidden, seed)
        spec = fm.input_spec(jb_records, self.variant, "joint-base")
        spec["per_day_zscore"] = True
        config = model_cache.cache_config(decoder, spec, lib.TARGET_SPEC, fm.session_dir(f"cv-out-{day}"), self.keep,
                                          tr, va, excluded=ex)

        def fit_base():
            return decoder.fit(X, y, tr, va, ex)
        jb, _, trained = model_cache.get_or_train(f"GRUjoint_h{decoder.hidden}", config, fit_base, fm.models_dir())
        jb_key = model_cache.cache_key(config)
        self.note("joint_base", trained, jb_key)
        segments = lib.train_val_segments(z_adapt, lib.FT_TRAIN_FRAC)
        X, y, tr, va, ex, _ = lib.stack(segments, all_cols)
        if fm.QUICK["on"]:
            ftd = lib.FineTunedGRU(jb, jb_key, self.lr, seed, max_epochs=2, patience=1)
        else:
            ftd = lib.FineTunedGRU(jb, jb_key, self.lr, seed)
        spec = fm.input_spec(z_adapt, self.variant, "joint-fine-tune")
        spec["per_day_zscore"] = True
        config = model_cache.cache_config(ftd, spec, lib.TARGET_SPEC, fm.session_dir(f"cv-out-{day}"), self.keep,
                                          tr, va, excluded=ex)

        def fit_ft():
            return ftd.fit(X, y, tr, va, ex)
        ft, _, trained = model_cache.get_or_train(f"GRUjointft_h{jb.hidden}", config, fit_ft, fm.models_dir())
        self.note("joint_fine_tune", trained, model_cache.cache_key(config))
        inputs = []
        for rec in evaluate:
            inputs.append(lib.per_day_zscored(rec, self.keep, mu, sd)["X"])
        return ft, inputs

    def note(self, kind, trained, key):
        if trained:
            self.trained[kind].append(key)

    # ---------------------------------------------------------------- predictions
    def pairs(self, seed, day, joint, n0):
        """[(y_true, y_pred)] per evaluation part, eval-mask bins only."""
        key = (seed, day, joint, n0)
        if key in self.cache:
            return self.cache[key]
        if joint:
            model, inputs = self.joint(seed, day)
        else:
            model, inputs = self.arm_c(seed, day)
        out = []
        evaluate = self.parts[day][2]
        for rec, X in zip(evaluate, inputs):
            if n0 is not None:
                X = lib.online_normalized(X, model, n0)
            pred = model.predict(X)
            mask = rec["eval_mask"]
            out.append((rec["y"][mask], pred[mask]))
        self.cache[key] = out
        return out

    def prediction_sets(self, state):
        """A state's prediction sets: one per seed (seeds 1-5), or one 10-seed ensemble. {day: [(y, pred)]}."""
        sets = []
        if state["ensemble"]:
            ens = {}
            for day in fm.folds():
                parts = None
                for seed in seeds_ensemble():
                    ps = self.pairs(seed, day, state["joint"], state["n0"])
                    if parts is None:
                        parts = []
                        for y_true, y_pred in ps:
                            parts.append([y_true, y_pred.astype(np.float64)])
                    else:
                        for i in range(len(ps)):
                            parts[i][1] = parts[i][1] + ps[i][1]
                averaged = []
                for y_true, total in parts:
                    averaged.append((y_true, total / len(seeds_ensemble())))
                ens[day] = averaged
            sets.append(ens)
        else:
            for seed in seeds_single():
                per = {}
                for day in fm.folds():
                    per[day] = self.pairs(seed, day, state["joint"], state["n0"])
                sets.append(per)
        return sets

    def score(self, state):
        values = []
        for s in self.prediction_sets(state):
            per_day = []
            for day in sorted(s):
                per_day.append(lib.day_r2(s[day]))
            values.append(np.mean(per_day))
        return float(np.mean(values))

    def gain(self, current, candidate):
        """Mean gain and paired block-bootstrap 95% CI of candidate - current."""
        def stats(state):
            out = []
            for s in self.prediction_sets(state):
                per = {}
                for day in s:
                    blocks = []
                    for y_true, y_pred in s[day]:
                        blocks.append(lib.block_stats(y_true, y_pred, lib.BOOT_BLOCK))
                    per[day] = np.concatenate(blocks)
                out.append(per)
            return out
        a, b = stats(current), stats(candidate)
        n_blocks = {}
        ones = {}
        for day in a[0]:
            n_blocks[day] = a[0][day].shape[0]
            ones[day] = np.ones(n_blocks[day])
        point = lib.state_r2_from_stats(b, ones) - lib.state_r2_from_stats(a, ones)
        rng = np.random.default_rng(lib.BOOT_SEED)
        draws = []
        for _ in range(n_boot()):
            counts = {}
            for day in sorted(n_blocks):
                pick = rng.integers(0, n_blocks[day], n_blocks[day])
                counts[day] = np.bincount(pick, minlength=n_blocks[day]).astype(np.float64)
            draws.append(lib.state_r2_from_stats(b, counts) - lib.state_r2_from_stats(a, counts))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return float(point), float(lo), float(hi)


def describe(state):
    n0 = state["n0"]
    if n0 is None:
        n0 = "no update"
    return {"ensemble": state["ensemble"], "n0": n0, "joint_base": state["joint"]}


def run_variant(variant, hidden, lr, decisions=None):
    """Run the ladder. decisions=None: decide (all channels). Otherwise follow the given path (rule 13 line)."""
    lad = Ladder(variant, hidden, lr)
    state = {"ensemble": False, "n0": None, "joint": False}
    steps = []
    start = lad.score(state)
    fm.progress(f"ladder {variant}: start (arm (c), seeds 1-5) scored")
    # step 1: ensemble
    cand = dict(state, ensemble=True)
    g, lo, hi = lad.gain(state, cand)
    keep = lib.keep_piece(g, lo)
    if decisions is not None:
        keep = decisions[0]["kept"]
    steps.append({"step": "ensemble", "candidate": describe(cand), "gain": g, "ci_low": lo, "ci_high": hi,
                  "score_before": lad.score(state), "score_candidate": lad.score(cand), "kept": keep})
    if keep:
        state = cand
    fm.progress(f"ladder {variant}: step 1 (ensemble) done")
    # step 2: seeded normalization
    n0_scores = {}
    for n0 in lib.N0_GRID:
        n0_scores[n0] = lad.score(dict(state, n0=n0))
    chosen = lib.choose_n0(n0_scores)
    if decisions is not None:
        chosen = decisions[1]["chosen_n0_raw"]
    cand = dict(state, n0=chosen)
    if chosen is None:
        g, lo, hi = 0.0, 0.0, 0.0
    else:
        g, lo, hi = lad.gain(state, cand)
    keep = lib.keep_piece(g, lo)
    if decisions is not None:
        keep = decisions[1]["kept"]
    n0_table = {}
    for n0 in n0_scores:
        name = str(n0)
        if n0 is None:
            name = "no update"
        n0_table[name] = n0_scores[n0]
    steps.append({"step": "seeded normalization", "n0_scores": n0_table, "chosen_n0": describe(cand)["n0"],
                  "chosen_n0_raw": chosen, "candidate": describe(cand), "gain": g, "ci_low": lo, "ci_high": hi,
                  "kept": keep})
    if keep:
        state = cand
    fm.progress(f"ladder {variant}: step 2 (seeded normalization) done")
    # step 3: joint base
    cand = dict(state, joint=True)
    g, lo, hi = lad.gain(state, cand)
    keep = lib.keep_piece(g, lo)
    if decisions is not None:
        keep = decisions[2]["kept"]
    steps.append({"step": "joint base", "candidate": describe(cand), "gain": g, "ci_low": lo, "ci_high": hi,
                  "score_before": lad.score(state), "score_candidate": lad.score(cand), "kept": keep})
    if keep:
        state = cand
    fm.progress(f"ladder {variant}: step 3 (joint base) done")
    any_kept = False
    for s in steps:
        if s["kept"]:
            any_kept = True
    final = dict(state)
    fallback = False
    if not any_kept:
        final = {"ensemble": True, "n0": None, "joint": False}
        fallback = True
    out = {"variant": variant, "n_channels": int(len(lad.keep)), "start_score": start, "steps": steps,
           "final_state": describe(final), "fallback_used": fallback, "final_score": lad.score(final),
           "models_trained": lad.trained}
    for s in steps:
        fm.log_row({"stage": "ladder", "variant": variant, "arm": "d", "hidden": hidden, "lr": lr, "seed": "",
                    "scope": f"ladder step: {s['step']} (gain; kept {s['kept']})", "day": "", "r2": s["gain"],
                    "n_bins": "", "epochs": "", "val_r2": "", "model_key": ""})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    fm.QUICK["on"] = a.quick
    common.start_run([fm.LOCAL_CSV, LADDER_JSON], allow_dirty=a.quick, quick=a.quick)
    fm.progress(f"ladder start (commit {common._git_commit()}, quick {a.quick})")
    selection = fm.read_json(fm.SELECTION_JSON)
    hidden, lr = selection["hidden"]["choice"], selection["lr"]["choice"]
    result = {"spec": "docs/specs/falcon-m2-v3.md (sha256 15237b73b670)", "hidden": hidden, "lr": lr,
              "commit": common._git_commit(), "variants": {}}
    main_path = run_variant("all", hidden, lr)
    result["variants"]["all"] = main_path
    if "nodup" in fm.variants():
        result["variants"]["nodup"] = run_variant("nodup", hidden, lr, decisions=main_path["steps"])
    result["arm_d"] = main_path["final_state"]
    fm.write_json(LADDER_JSON, result)
    fm.progress("ladder done")


if __name__ == "__main__":
    main()
