"""Experiment E: the summary rebuilt from saved per-session scores (--summary-only) is bit-identical to the
in-memory path (experiments/drift.py; Willa, 2026-11-11). Synthetic scores with the keys, seeds, groups and
info fields a real run produces, including a late session aligned at reduced k (the sensitivity path)."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import bootstrap
import drift

DAYS = {"s14": 14, "s15": 15, "s28": 28, "s31": 31, "s238": 238, "s462": 462, "s463": 463, "s492": 492,
        "s494": 494, "s508": 508}


def model_seeds():
    seeds = {}
    for name in drift.LINEAR:
        seeds[name] = [0]
    for name in ["GRU", "Transformer", "GRU+dropout", "PC GRU"]:
        seeds[name] = list(drift.SEEDS)
    seeds["PC Wiener"] = [0]
    return seeds


def scored(rng, y, bins, quality):
    prediction = quality * y + rng.normal(scale=1.0, size=y.shape)
    return bootstrap.trial_stats(y, prediction, bins)


def trials(rng, n_trials, n_bins=12):
    y = rng.normal(size=(n_trials * n_bins, 2))
    bins = []
    for t in range(n_trials):
        bins.append(np.arange(t * n_bins, (t + 1) * n_bins))
    return y, bins


def synthetic_variant(variant, seed):
    rng = np.random.default_rng(seed)
    seeds = model_seeds()
    y0, bins0 = trials(rng, 30)
    stats0 = {}
    for name, ss in seeds.items():
        for s in ss:
            stats0.setdefault(name, {})[s] = scored(rng, y0, bins0, 2.0)
    stats, n_trials, infos = {}, {}, {}
    for session_name, day in DAYS.items():
        n = int(rng.integers(15, 25))
        y, bins = trials(rng, n)
        decay = 2.0 / (1 + np.log10(day))
        session_stats = {}
        for name, ss in seeds.items():
            conditions = ["naive"]
            if name.startswith("PC "):
                conditions += ["aligned (CCA)", "aligned (Procrustes)"]
            elif name in drift.H4_DECODERS or name == "GRU+dropout":
                conditions.append("re-normalized")
            for condition in conditions:
                for s in ss:
                    session_stats.setdefault((name, condition), {})[s] = scored(rng, y, bins, decay + rng.uniform(0, .5))
            if variant == "all units" and (name in drift.H4_DECODERS or name == "PC Wiener"):
                full = [0]
                if name not in drift.LINEAR and name != "PC Wiener":
                    full = list(drift.FULL_SEEDS)
                for s in full:
                    session_stats.setdefault((name, "full recalibration"), {})[s] = scored(rng, y, bins, 1.8)
        for key, by_seed in session_stats.items():
            for s, array in by_seed.items():
                stats.setdefault(key, {}).setdefault(session_name, {})[s] = array
        dims = {"M1": 10, "PMd": 15}
        if session_name == "s494":
            dims = {"M1": 8, "PMd": 15}
        info = {"dropped_units": [1, 7], "aligned_own_channels": {"M1": 12, "PMd": 20}, "aligned_dims": dims,
                "aligned_own_channels_not_day0": 14, "aligned_reduced_k": session_name == "s494",
                "n_cal": int(rng.integers(30, 40)), "n_train_trials": 350, "targets_in_calibration": 8,
                "day0_channels_below_filter_on_day_d": 30, "day_d_channels_unused": 12,
                "channel_survival": float(1 / (1 + np.log10(day)) + rng.uniform(0, .1)),
                "total_rate_vs_day0": float(rng.uniform(.5, 1)), "n_sorted_units": 60,
                "behaviour_similarity": float(rng.uniform(.8, 1))}
        n_trials[session_name] = n
        infos[session_name] = (day, info)
    day0_rows = [{"variant": variant, "session": "day0", "day": 0, "group": "day 0", "decoder": "",
                  "condition": "channels", "value": 75, "note": "PC dims {'M1': 10, 'PMd': 15}"}]
    excluded = [{"session": "sX", "day": 143, "group": "middle", "reason": "no PMd electrodes (spec v2 rule)",
                 "electrodes": {"M1": 96}}]
    return {"variant": variant, "dims0": [10, 15], "n_test0": 30, "stats0": stats0, "stats": stats,
            "n_trials": n_trials, "infos": infos, "day0_rows": day0_rows, "excluded": excluded}


def save(scores, folder):
    drift.save_day0_scores(folder, scores["variant"], scores["dims0"], scores["n_test0"], scores["stats0"],
                           scores["day0_rows"], list(scores["infos"]), scores["excluded"])
    per_session = {}
    for key, by_session in scores["stats"].items():
        for session_name, by_seed in by_session.items():
            per_session.setdefault(session_name, {})[key] = by_seed
    for session_name, (day, info) in scores["infos"].items():
        drift.save_session_scores(folder, session_name, day, info, scores["n_trials"][session_name],
                                  per_session[session_name])


def test_summary_from_saved_scores_is_bit_identical_to_the_in_memory_summary(tmp_path):
    per_variant = []
    for index, variant in enumerate(drift.VARIANTS):
        per_variant.append(synthetic_variant(variant, index))
    rows_mem, summary_mem = drift.build_outputs(per_variant, quick=True)

    loaded = []
    for scores in per_variant:
        folder = tmp_path / drift.VARIANT_TAGS[scores["variant"]]
        save(scores, folder)
        loaded.append(drift.load_variant_scores(folder))
    rows_disk, summary_disk = drift.build_outputs(loaded, quick=True)

    assert repr(rows_disk) == repr(rows_mem)
    assert repr(summary_disk) == repr(summary_mem)
    quantities = []
    for row in summary_mem:
        quantities.append(row["quantity"])
    assert "H4 verdict" in quantities and "H5 verdict" in quantities
    assert "H5 verdict (sensitivity: reduced-k late sessions excluded)" in quantities


def test_load_refuses_when_a_session_was_not_scored(tmp_path):
    scores = synthetic_variant("all units", 0)
    folder = tmp_path / "all_units"
    save(scores, folder)
    (folder / "s508.json").unlink()
    try:
        drift.load_variant_scores(folder)
    except RuntimeError as error:
        assert "s508" in str(error)
    else:
        raise AssertionError("an incomplete score folder was accepted")
