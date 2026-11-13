"""Cache gate for FALCON M2 (experiments/falcon_m2.py; spec docs/specs/falcon-m2-v1.md). Run before any of its
numbers is read. Every model whose input spec carries "experiment": "falcon_m2" must be one this gate requests,
and every request of each finished stage must be cached and load.

Requests are rebuilt here independently of falcon_m2.py and falcon_m2_lib.py, from the raw files (falcon_challenge's
loader and tags) and the recorded choices:
  - masks: per file, the first round(0.85 T) bins train and the rest stop early (base models); the first
    round(0.8 T) / the rest (fine-tunes); eval-mask bins only; files stacked in sorted-path order with one
    excluded gap bin between files;
  - simulated held-out days: each left-out-day file cut at round(0.1 T), the parts named "<tag>[start:stop]";
  - channels: all 96, or without checks/unit_synchrony_falcon_m2.json's dropped channels ("nodup");
  - stages, by their outputs: select (results/falcon_m2_selection.json "hidden"), ftselect ("lr"), cv
    (results/falcon_m2_cv.json), final (results/falcon_m2_minival.json).
Read-only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import model_cache                                  # noqa: E402
from decoders.rnn import GRUDecoder                 # noqa: E402

M2 = Path.home() / "falcon-challenge" / "data" / "m2"
MODELS = REPO / "models"
SELECTION = REPO / "results" / "falcon_m2_selection.json"
CV = REPO / "results" / "falcon_m2_cv.json"
MINIVAL = REPO / "results" / "falcon_m2_minival.json"
LADDER = REPO / "results" / "falcon_m2_ladder.json"
ARM_D = REPO / "results" / "falcon_m2_arm_d.json"
SYNC = REPO / "checks" / "unit_synchrony_falcon_m2.json"
HELD_IN_DAYS = ["20201019", "20201020", "20201027", "20201028"]
HELD_OUT_DAYS = ["20201030", "20201118", "20201119", "20201124"]
TARGET = {"variables": ["finger_vel_0", "finger_vel_1"], "source": "falcon_challenge.load_nwb"}

pytestmark = pytest.mark.skipif(not SELECTION.exists(), reason="FALCON M2 has not been trained")


def files(split):
    from falcon_challenge.config import FalconConfig, FalconTask
    from falcon_challenge.dataloaders import load_nwb
    config = FalconConfig(task=FalconTask.m2)
    out = []
    for path in sorted((M2 / split).glob("*.nwb")):
        _, _, _, mask = load_nwb(path, dataset=FalconTask.m2)
        tag = config.hash_dataset(path.stem)
        out.append({"tag": tag, "day": tag.split("_")[-1], "mask": np.asarray(mask, dtype=bool), "name": tag})
    return out


def cut(rec, frac):
    T = len(rec["mask"])
    c = int(round(frac * T))
    first = {"tag": rec["tag"], "day": rec["day"], "mask": rec["mask"][:c], "name": f"{rec['tag']}[0:{c}]"}
    rest = {"tag": rec["tag"], "day": rec["day"], "mask": rec["mask"][c:], "name": f"{rec['tag']}[{c}:{T}]"}
    return first, rest


def masks(recs, train_frac):
    train, val, excluded = [], [], []
    for i, rec in enumerate(recs):
        if i > 0:
            train.append([False])
            val.append([False])
            excluded.append([True])
        T = len(rec["mask"])
        c = int(round(train_frac * T))
        t = np.zeros(T, dtype=bool)
        t[:c] = True
        train.append(t & rec["mask"])
        val.append((~t) & rec["mask"])
        excluded.append(np.zeros(T, dtype=bool))
    return np.concatenate(train), np.concatenate(val), np.concatenate(excluded)


def keep(variant):
    if variant == "all":
        return np.arange(96)
    dropped = json.loads(SYNC.read_text())["dropped_channels"]
    out = []
    for ch in range(96):
        if ch not in dropped:
            out.append(ch)
    return np.asarray(out)


def spec(recs, variant, role):
    names = []
    for rec in recs:
        names.append(rec["name"])
    out = {"experiment": "falcon_m2", "smooth_sd_bins": 2.5, "files": names, "variant": variant, "role": role,
           "eval_mask_bins": True}
    if role.startswith("joint"):
        out["per_day_zscore"] = True          # arm (d) ladder (spec v3)
    return out


class Requests:
    def __init__(self):
        self.items = []                 # (label, config)

    def base(self, recs, hidden, seed, variant, scope):
        train, val, excluded = masks(recs, 0.85)
        config = model_cache.cache_config(GRUDecoder(hidden=hidden, seed=seed), spec(recs, variant, "base"), TARGET,
                                          f"falcon_m2-{scope}", keep(variant), train, val, excluded=excluded)
        self.items.append((f"GRU_h{hidden}", config))
        return config

    def fine_tune(self, base_config, recs, hidden, lr, seed, variant, scope):
        import falcon_m2_lib
        path = model_cache.model_path(MODELS, f"GRU_h{hidden}", base_config)
        base = model_cache.load_model(path, base_config)
        decoder = falcon_m2_lib.FineTunedGRU(base, model_cache.cache_key(base_config), lr, seed)
        train, val, excluded = masks(recs, 0.8)
        config = model_cache.cache_config(decoder, spec(recs, variant, "fine-tune"), TARGET, f"falcon_m2-{scope}",
                                          keep(variant), train, val, excluded=excluded)
        self.items.append((f"GRUft_h{hidden}", config))

    def joint(self, recs, adapt, hidden, lr, seed, variant, scope):
        """Arm (d) ladder (spec v3): joint base on recs + adapt (per-day z-scored), then its fine-tune on adapt."""
        import falcon_m2_lib
        train, val, excluded = masks(recs + adapt, 0.85)
        base_config = model_cache.cache_config(GRUDecoder(hidden=hidden, seed=seed), spec(recs + adapt, variant, "joint-base"),
                                               TARGET, f"falcon_m2-{scope}", keep(variant), train, val, excluded=excluded)
        self.items.append((f"GRUjoint_h{hidden}", base_config))
        base = model_cache.load_model(model_cache.model_path(MODELS, f"GRUjoint_h{hidden}", base_config), base_config)
        decoder = falcon_m2_lib.FineTunedGRU(base, model_cache.cache_key(base_config), lr, seed)
        train, val, excluded = masks(adapt, 0.8)
        config = model_cache.cache_config(decoder, spec(adapt, variant, "joint-fine-tune"), TARGET, f"falcon_m2-{scope}",
                                          keep(variant), train, val, excluded=excluded)
        self.items.append((f"GRUjointft_h{hidden}", config))

    def joint_full(self, held_in, held_out, hidden, lr, seed):
        """Arm (d) final (spec v3): joint base on the 13 calibration files (per-day z-scored, days in order,
        held-in days first), then its fine-tune per held-out day on that day's files."""
        import falcon_m2_lib
        recs = by_day_order(held_in) + by_day_order(held_out)
        train, val, excluded = masks(recs, 0.85)
        base_config = model_cache.cache_config(GRUDecoder(hidden=hidden, seed=seed), spec(recs, "all", "joint-base"), TARGET,
                                               "falcon_m2-heldin-heldout-joint", keep("all"), train, val, excluded=excluded)
        self.items.append((f"GRUjoint_h{hidden}", base_config))
        base = model_cache.load_model(model_cache.model_path(MODELS, f"GRUjoint_h{hidden}", base_config), base_config)
        for day in HELD_OUT_DAYS:
            day_recs = []
            for rec in held_out:
                if rec["day"] == day:
                    day_recs.append(rec)
            decoder = falcon_m2_lib.FineTunedGRU(base, model_cache.cache_key(base_config), lr, seed)
            train, val, excluded = masks(day_recs, 0.8)
            config = model_cache.cache_config(decoder, spec(day_recs, "all", "joint-fine-tune"), TARGET, f"falcon_m2-day-{day}",
                                              keep("all"), train, val, excluded=excluded)
            self.items.append((f"GRUjointft_h{hidden}", config))


def by_day_order(recs):
    """Records grouped by day in sorted day order, file order kept within a day."""
    days = []
    for rec in recs:
        if rec["day"] not in days:
            days.append(rec["day"])
    out = []
    for day in sorted(days):
        for rec in recs:
            if rec["day"] == day:
                out.append(rec)
    return out


def variants():
    out = ["all"]
    if len(json.loads(SYNC.read_text())["dropped_channels"]) > 0:
        out.append("nodup")
    return out


@pytest.fixture(scope="module")
def requests():
    held_in = files("held_in_calib")
    held_out = files("held_out_calib")
    assert len(held_in) == 7 and len(held_out) == 6
    selection = json.loads(SELECTION.read_text())
    req = Requests()

    def fold(day):
        train, test = [], []
        for rec in held_in:
            if rec["day"] == day:
                test.append(rec)
            else:
                train.append(rec)
        adapt, rest = [], []
        for rec in test:
            a, b = cut(rec, 0.1)
            adapt.append(a)
            rest.append(b)
        return train, adapt
    for size in selection["hidden"]["scores"]:
        for day in HELD_IN_DAYS:
            req.base(fold(day)[0], int(size), 0, "all", f"cv-out-{day}")
    hidden = selection["hidden"]["choice"]
    if "lr" in selection:
        for lr in selection["lr"]["scores"]:
            for day in HELD_IN_DAYS:
                train, adapt = fold(day)
                base = req.base(train, hidden, 0, "all", f"cv-out-{day}")
                req.fine_tune(base, adapt, hidden, float(lr), 0, "all", f"cv-out-{day}")
    if CV.exists():
        lr = selection["lr"]["choice"]
        for variant in variants():
            for seed in [1, 2, 3, 4, 5]:
                for day in HELD_IN_DAYS:
                    train, adapt = fold(day)
                    base = req.base(train, hidden, seed, variant, f"cv-out-{day}")
                    req.fine_tune(base, adapt, hidden, lr, seed, variant, f"cv-out-{day}")
    if LADDER.exists():
        lr = selection["lr"]["choice"]
        ladder = json.loads(LADDER.read_text())
        steps = ladder["variants"]["all"]["steps"]
        ensemble_kept = steps[0]["kept"]
        joint_seeds = [1, 2, 3, 4, 5]
        if ensemble_kept:
            joint_seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        for variant in variants():
            for seed in [6, 7, 8, 9, 10]:                  # step 1 (ensemble) needs arm (c) at seeds 6-10
                for day in HELD_IN_DAYS:
                    train, adapt = fold(day)
                    base = req.base(train, hidden, seed, variant, f"cv-out-{day}")
                    req.fine_tune(base, adapt, hidden, lr, seed, variant, f"cv-out-{day}")
            for seed in joint_seeds:                       # step 3 (joint base), tried on the current state
                for day in HELD_IN_DAYS:
                    train, adapt = fold(day)
                    req.joint(train, adapt, hidden, lr, seed, variant, f"cv-out-{day}")
    if ARM_D.exists():
        lr = selection["lr"]["choice"]
        state = json.loads(ARM_D.read_text())["state"]
        members = [1]
        if state["ensemble"]:
            members = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        for seed in members:
            if state["joint_base"]:
                req.joint_full(held_in, held_out, hidden, lr, seed)
            else:
                base = req.base(held_in, hidden, seed, "all", "heldin-all")
                for day in HELD_OUT_DAYS:
                    recs = []
                    for rec in held_out:
                        if rec["day"] == day:
                            recs.append(rec)
                    req.fine_tune(base, recs, hidden, lr, seed, "all", f"day-{day}")
    if MINIVAL.exists():
        lr = selection["lr"]["choice"]
        for variant in variants():
            for seed in [1, 2, 3, 4, 5]:
                base = req.base(held_in, hidden, seed, variant, "heldin-all")
                if variant == "all" and seed == 1:
                    for day in HELD_OUT_DAYS:
                        recs = []
                        for rec in held_out:
                            if rec["day"] == day:
                                recs.append(rec)
                        req.fine_tune(base, recs, hidden, lr, 1, "all", f"day-{day}")
    return req.items


def cached_falcon_sidecars():
    out = set()
    for sidecar in MODELS.glob("*/*.json"):
        config = json.loads(sidecar.read_text())["config"]
        if config["input"].get("experiment") == "falcon_m2":
            out.add(sidecar)
    return out


def test_every_falcon_m2_model_is_requested_and_every_request_is_cached(requests):
    wanted = set()
    for label, config in requests:
        wanted.add(model_cache.model_path(MODELS, label, config).with_suffix(".json"))
    cached = cached_falcon_sidecars()
    assert len(wanted) > 0
    assert cached == wanted, (sorted(cached - wanted)[:3], sorted(wanted - cached)[:3])


def test_every_request_loads(requests):
    n = 0
    for label, config in requests:
        model_cache.load_model(model_cache.model_path(MODELS, label, config), config)
        n = n + 1
    assert n == len(requests) and n > 0
    print(f"\nFALCON M2 models matched and loaded: {n}")


def test_selection_scores_match_the_seed0_models_rows():
    import csv
    rows = []
    with open(REPO / "results" / "falcon_m2_local.csv") as f:
        for row in csv.DictReader(f):
            if row["stage"] == "select":
                rows.append(row)
    selection = json.loads(SELECTION.read_text())
    for size, score in selection["hidden"]["scores"].items():
        values = []
        for row in rows:
            if row["hidden"] == size:
                values.append(float(row["r2"]))
        assert len(values) == 4, (size, len(values))
        assert abs(np.mean(values) - score) < 1e-12
