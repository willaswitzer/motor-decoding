"""Unit tests for FALCON M2 (experiments/falcon_m2_lib.py, falcon/decode_m2.py; spec docs/specs/falcon-m2-v1.md).

  - arm (b)'s RunningNorm equals the closed-form running statistics with the prior, and is causal;
  - the streaming decoder (what the evaluator drives) equals the offline prediction, for arms (a) and (b);
  - FineTunedGRU starts from the base weights and records its base in params();
  - the score equals sklearn's variance-weighted R²; the bootstrap's block statistics reproduce it;
  - the selection rule: tie within 0.01 to the smaller value, frozen rule 10 at the edges;
  - splits are in time order and stacks keep chunks inside one file;
  - arm (c)'s tag map needs exactly 6 tags on 4 days; the data, if present, have 7/6/7 files.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "falcon"))
sys.path.insert(0, str(REPO))
import falcon_m2_lib as lib                  # noqa: E402
from decoders import causal_gaussian_smooth  # noqa: E402
from decoders.rnn import GRUDecoder, chunk_starts  # noqa: E402

HAVE_DATA = lib.M2_ROOT.exists()


def tiny_model(seed=0, n_in=96):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(0.3, size=(600, n_in)).astype(np.float32)
    X = causal_gaussian_smooth(counts, lib.SMOOTH_SD_BINS)
    y = rng.normal(size=(600, 2)).astype(np.float32)
    train = np.zeros(600, dtype=bool)
    train[:450] = True
    val = ~train
    return GRUDecoder(hidden=8, seed=seed, max_epochs=1, patience=1).fit(X, y, train, val), counts


def test_running_norm_matches_closed_form_with_prior():
    rng = np.random.default_rng(1)
    X = rng.normal(2.0, 3.0, size=(300, 5))
    mu0, var0, n0 = rng.normal(size=5), rng.uniform(0.5, 2, size=5), 250
    norm = lib.RunningNorm(mu0, var0, n0)
    for t in range(300):
        norm.update(X[t])
        n = n0 + t + 1
        mean = (n0 * mu0 + X[: t + 1].sum(0)) / n
        second = (n0 * (var0 + mu0 ** 2) + (X[: t + 1] ** 2).sum(0)) / n
        assert np.allclose(norm.mean, mean, atol=1e-10)
        assert np.allclose(norm.sd() ** 2, second - mean ** 2, atol=1e-9)


def test_running_norm_floor_gives_zero():
    norm = lib.RunningNorm(np.zeros(2), np.array([0.0, 1.0]), 10)
    norm.update(np.array([0.0, 1.0]))
    z = norm.zscore(np.array([0.0, 1.0]))
    assert z[0] == 0.0 and z[1] != 0.0


def test_online_normalization_is_causal():
    model, counts = tiny_model()
    X = causal_gaussian_smooth(counts, lib.SMOOTH_SD_BINS)
    changed = X.copy()
    changed[400:] = changed[400:] * 5 + 1
    a = lib.online_normalized(X, model)
    b = lib.online_normalized(changed, model)
    assert np.array_equal(a[:400], b[:400])
    assert not np.array_equal(a[400:], b[400:])


def test_online_normalized_inputs_reach_the_net_as_the_running_zscores():
    model, counts = tiny_model()
    X = causal_gaussian_smooth(counts, lib.SMOOTH_SD_BINS)
    Xp = lib.online_normalized(X, model)
    norm = lib.RunningNorm(model.x_mu, model.x_sd.astype(np.float64) ** 2, lib.N0)
    for t in range(50):
        norm.update(X[t])
        z = (Xp[t] - model.x_mu) / model.x_sd
        assert np.allclose(z, norm.zscore(X[t]), atol=1e-4)


class FakeConfig:
    def hash_dataset(self, stem):
        return stem


@pytest.mark.parametrize("arm", ["a", "b"])
def test_streaming_decoder_equals_offline_prediction(arm):
    pytest.importorskip("falcon_challenge")
    import decode_m2
    model, counts = tiny_model()
    decoder = decode_m2.M2Decoder(FakeConfig(), arm, model)
    decoder.reset(["Run1_20201019"])
    stream = []
    for t in range(len(counts)):
        stream.append(decoder.predict(counts[t:t + 1])[0])
    stream = np.asarray(stream)
    X = causal_gaussian_smooth(counts, lib.SMOOTH_SD_BINS)
    if arm == "b":
        X = lib.online_normalized(X, model)
    offline = model.predict(X)
    assert np.allclose(stream, offline, atol=1e-4), np.abs(stream - offline).max()
    decoder.reset(["Run2_20201019"])                # reset restarts history and state
    assert np.allclose(decoder.predict(counts[:1])[0], offline[0], atol=1e-4)


def test_streaming_smoothing_is_exactly_the_offline_smoothing():
    pytest.importorskip("falcon_challenge")
    import decode_m2
    model, counts = tiny_model()
    decoder = decode_m2.M2Decoder(FakeConfig(), "a", model)
    decoder.reset(["x"])
    X = causal_gaussian_smooth(counts, lib.SMOOTH_SD_BINS)
    for t in range(40):
        assert np.array_equal(decoder.smooth_step(counts[t]), X[t])


def test_arm_c_tag_map_counts():
    pytest.importorskip("falcon_challenge")
    import decode_m2
    model, _ = tiny_model()
    tags = ["Run1_20201030", "Run2_20201030", "Run1_20201118", "Run1_20201119", "Run1_20201124", "Run2_20201124"]
    days = {"20201030": model, "20201118": model, "20201119": model, "20201124": model}
    decode_m2.check_tag_map(tags, days)
    with pytest.raises(ValueError):
        decode_m2.check_tag_map(tags[:5], days)
    three = dict(days)
    del three["20201124"]
    with pytest.raises(ValueError):
        decode_m2.check_tag_map(tags, three)
    decoder = decode_m2.M2Decoder(FakeConfig(), "c", model, days, ["Run1_20201019"], tags)
    with pytest.raises(KeyError):
        decoder.model_for("Run1_20991231")


def test_fine_tuned_gru_starts_from_the_base_weights():
    base, _ = tiny_model()
    ft = lib.FineTunedGRU(base, "abc123", lr=1e-4, seed=1)
    net = ft._build_net(96)
    for name, value in base.net.state_dict().items():
        assert torch.equal(net.state_dict()[name], value)
    assert ft.params()["warm_start_from"] == "abc123"
    assert ft.params()["lr"] == 1e-4 and ft.max_epochs == lib.FT_MAX_EPOCHS and ft.patience == lib.FT_PATIENCE


def test_score_is_sklearn_variance_weighted_and_block_stats_reproduce_it():
    from sklearn.metrics import r2_score
    rng = np.random.default_rng(3)
    y = rng.normal(size=(523, 2)) * np.array([1.0, 4.0])
    p = y + rng.normal(size=(523, 2))
    expected = r2_score(y, p, multioutput="variance_weighted")
    assert abs(lib.r2_vw(y, p) - expected) < 1e-12
    stats = lib.block_stats(y, p, lib.BOOT_BLOCK)
    assert stats.shape[0] == 11                       # 523 bins in 50-bin blocks, last one partial
    assert abs(lib.r2_from_stats(stats.sum(0)) - expected) < 1e-9


def test_selection_tie_goes_to_smaller_and_rule10_extends():
    calls = []

    def score(v):
        calls.append(v)
        table = {64: 0.505, 128: 0.50, 256: 0.505, 512: 0.40}
        return table[v]
    choice, scored = lib.select(score, [128, 256, 512], lib.larger_size, lib.smaller_size)
    assert choice == 128 and 64 in scored             # 64 gains < 0.01: not taken
    table = {128: 0.40, 256: 0.45, 512: 0.50, 1024: 0.52, 2048: 0.525}
    choice, scored = lib.select(lambda v: table[v], [128, 256, 512], lib.larger_size, lib.smaller_size)
    assert choice == 1024 and 2048 in scored
    lrs = {1e-4: 0.30, 3e-4: 0.31, 1e-3: 0.35, 3e-3: 0.355}
    choice, _ = lib.select(lambda v: lrs[v], lib.LR_GRID, lib.larger_lr, lib.smaller_lr)
    assert choice == 1e-3


def test_splits_are_in_time_order_and_stacks_keep_chunks_in_one_file():
    rec = {"tag": "t", "day": "d", "path": Path("x"), "counts": np.arange(1000 * 96, dtype=np.float32).reshape(1000, 96) % 5,
           "y": np.zeros((1000, 2), dtype=np.float32), "eval_mask": np.ones(1000, dtype=bool)}
    rec["X"] = causal_gaussian_smooth(rec["counts"], lib.SMOOTH_SD_BINS)
    first, rest = lib.split_at(rec, 0.1)
    assert first["span"] == [0, 100] and rest["span"] == [100, 1000]
    assert np.array_equal(rest["X"], causal_gaussian_smooth(rec["counts"][100:], lib.SMOOTH_SD_BINS))
    segs = lib.train_val_segments([rec, rec], lib.BASE_TRAIN_FRAC)
    assert segs[0]["train"][:850].all() and not segs[0]["train"][850:].any() and segs[0]["val"][850:].all()
    X, y, train, val, excluded, bounds = lib.stack(segs, np.arange(96))
    assert bounds == [(0, 1000), (1001, 2001)] and excluded[1000] and excluded.sum() == 1
    starts = chunk_starts(train, 100, 10, excluded)
    for s in starts:
        assert not (s < 1000 and s + 100 > 1000)


@pytest.mark.skipif(not HAVE_DATA, reason="FALCON M2 data not on this machine")
def test_data_has_the_expected_files_and_days():
    counts = {}
    for split in lib.EXPECTED_FILES:
        counts[split] = len(lib.list_files(split))
    assert counts == {"held_in_calib": 7, "held_out_calib": 6, "minival": 7}
    days = set()
    for path in lib.list_files("held_out_calib"):
        days.add(lib.day_of(lib.tag_of(path)))
    assert sorted(days) == lib.HELD_OUT_DAYS


# ---------------------------------------------------------------- arm (d) ladder (spec falcon-m2-v3)
def test_ladder_keeps_a_piece_only_at_gain_001_and_lower_bound_above_0():
    assert lib.keep_piece(0.010, 0.001)
    assert not lib.keep_piece(0.009, 0.005)                 # gain below 0.01
    assert not lib.keep_piece(0.05, 0.0)                    # lower bound not above 0
    assert not lib.keep_piece(0.05, -0.01)


def test_n0_ties_go_to_less_adaptation():
    assert lib.choose_n0({250: 0.40, 1250: 0.395, None: 0.30}) == 1250     # 1250 ties 250 within 0.01
    assert lib.choose_n0({250: 0.40, 1250: 0.35, None: 0.395}) is None      # no update ties the best
    assert lib.choose_n0({250: 0.42, 1250: 0.40, None: 0.30}) == 250        # a clear win for 250


def test_per_day_zscore_uses_the_days_statistics_and_kept_channels():
    rng = np.random.default_rng(0)
    X = rng.normal(3.0, 2.0, size=(500, 5)).astype(np.float32)
    X[:, 4] = 1.0                                          # a constant channel: centred only
    rec = {"X": X, "eval_mask": np.ones(500, bool), "tag": "t", "y": np.zeros((500, 2), np.float32)}
    keep = np.array([0, 2, 4])
    mu, sd = lib.day_stats([rec], keep)
    out = lib.per_day_zscored(rec, keep, mu, sd)
    assert out["X"].shape == (500, 3) and rec["X"].shape == (500, 5)
    assert np.allclose(out["X"][:, :2].mean(0), 0, atol=1e-5) and np.allclose(out["X"][:, :2].std(0), 1, atol=1e-4)
    assert np.allclose(out["X"][:, 2], 0)


def test_state_score_is_the_mean_over_sets_of_the_mean_over_days():
    rng = np.random.default_rng(1)
    sets, direct = [], []
    for s in range(3):
        per, days = {}, []
        for day in ("a", "b"):
            y = rng.normal(size=(120, 2))
            p = y + rng.normal(scale=0.5 + s, size=(120, 2))
            per[day] = lib.block_stats(y, p, 50)
            days.append(lib.r2_vw(y, p))
        sets.append(per)
        direct.append(np.mean(days))
    ones = {"a": np.ones(3), "b": np.ones(3)}
    assert abs(lib.state_r2_from_stats(sets, ones) - np.mean(direct)) < 1e-9


# ---------------------------------------------------------------- arm (d) streaming decoder (spec falcon-m2-v3)
def _plan(models, mu, sd, n0, n_tags=13):
    tags = {}
    for i in range(n_tags):
        tags[f"Run1_2020{i:04d}"] = {"models": models, "mu": mu, "sd": sd, "day": f"d{i}"}
    return {"tags": tags, "n0": n0, "keep": np.arange(96)}


@pytest.mark.parametrize("zscore,n0", [(False, None), (True, None), (True, 250), (False, 1250)])
def test_ensemble_decoder_streaming_equals_the_offline_ensemble(zscore, n0):
    pytest.importorskip("falcon_challenge")
    import decode_m2
    m1, counts = tiny_model(seed=0)
    m2, _ = tiny_model(seed=1)
    X = causal_gaussian_smooth(counts, lib.SMOOTH_SD_BINS)
    mu, sd = None, None
    Xin = X
    if zscore:
        mu, sd = X.mean(0).astype(np.float64), X.std(0).astype(np.float64)
        rec = {"X": X, "eval_mask": np.ones(len(X), bool)}
        Xin = lib.per_day_zscored(rec, np.arange(96), mu, sd)["X"]
    plan = _plan([m1, m2], mu, sd, n0)
    dec = decode_m2.M2EnsembleDecoder(FakeConfig(), plan)
    dec.reset([next(iter(plan["tags"]))])
    stream = []
    for t in range(len(counts)):
        stream.append(dec.predict(counts[t:t + 1])[0])
    total = None
    for m in (m1, m2):
        Xi = Xin
        if n0 is not None:
            Xi = lib.online_normalized(Xin, m, n0)
        p = m.predict(Xi).astype(np.float64)
        if total is None:
            total = p
        else:
            total = total + p
    assert np.allclose(np.asarray(stream), total / 2, atol=1e-4)


def test_ensemble_decoder_counts_tags_and_refuses_unknown_ones():
    pytest.importorskip("falcon_challenge")
    import decode_m2
    m1, _ = tiny_model(seed=0)
    with pytest.raises(ValueError, match="13"):
        decode_m2.M2EnsembleDecoder(FakeConfig(), _plan([m1], None, None, None, n_tags=12))
    dec = decode_m2.M2EnsembleDecoder(FakeConfig(), _plan([m1], None, None, None))
    with pytest.raises(KeyError):
        dec.reset(["Run9_99999999"])


# ---------------------------------------------------------------- phase tags with shared layers (spec v4)
def test_run_m2_takes_minival_or_test_only_and_lists_the_data(tmp_path):
    import run_m2
    assert not hasattr(run_m2, "detect_phase")
    (tmp_path / "m2" / "minival").mkdir(parents=True)
    (tmp_path / "m2" / "eval").mkdir()
    listing = run_m2.data_listing(tmp_path)
    assert len(listing) == 2
    assert listing[0].startswith("eval/") and listing[1].startswith("minival/")
    sys.argv = ["run_m2.py", "--arm", "a", "--exports", "x", "--evaluation", "local", "--phase", "auto"]
    with pytest.raises(SystemExit):
        run_m2.main()


def test_arm_dockerfile_has_a_phaseless_arm_stage_and_two_phase_stages():
    text = (REPO / "falcon" / "Dockerfile.m2").read_text()
    stages = text.split("\nFROM ")[1:]                               # [0] is the header comment
    assert len(stages) == 3
    assert "AS arm" in stages[0] and "PHASE=" not in stages[0]
    assert "${PHASE:?" in stages[0]                                  # an unset PHASE fails at start
    assert stages[1].strip().splitlines() == ["arm AS minival", "ENV PHASE=minival"]
    assert stages[2].strip().splitlines() == ["arm AS test", "ENV PHASE=test"]


def _inspect(phase=None, layers=None):
    env = ["PATH=/usr/bin", "ARM=a"]
    if phase is not None:
        env.append(f"PHASE={phase}")
    if layers is None:
        layers = ["sha256:1", "sha256:2"]
    return {"Id": f"sha256:{phase}", "Os": "linux", "Architecture": "amd64", "RootFS": {"Layers": list(layers)},
            "Config": {"Env": env, "Cmd": ["/bin/bash", "-c", "run"], "WorkingDir": "/workspace"}}


def test_phase_tag_check_passes_only_when_phase_is_the_only_difference():
    import check_phase_tags as ct
    problems, n_layers, n_fields = ct.compare(_inspect(), _inspect("minival"), _inspect("test"))
    assert problems == [] and n_layers == 2 and n_fields == 2
    bad = _inspect("test", layers=["sha256:1", "sha256:3"])                       # a file layer differs
    assert len(ct.compare(_inspect(), _inspect("minival"), bad)[0]) == 1
    bad = _inspect("test")
    bad["Config"]["Cmd"] = ["other"]                                              # another config field
    assert len(ct.compare(_inspect(), _inspect("minival"), bad)[0]) == 1
    bad = _inspect("test")
    bad["Config"]["Env"].append("EXTRA=1")                                        # another variable
    assert len(ct.compare(_inspect(), _inspect("minival"), bad)[0]) == 1
    assert len(ct.compare(_inspect(), _inspect("minival"), _inspect("minival"))[0]) == 1   # wrong phase
    assert len(ct.compare(_inspect("test"), _inspect("minival"), _inspect("test"))[0]) >= 1  # arm sets PHASE
    empty = ct.compare(_inspect(layers=[]), _inspect("minival", []), _inspect("test", []))
    assert empty[1] == 0 and len(empty[0]) == 1                                   # zero layers fails
    bad = _inspect("test")
    bad["Architecture"] = "arm64"
    assert len(ct.compare(_inspect(), _inspect("minival"), bad)[0]) == 1


# ---------------------------------------------------------------- P-F1 verdict (spec v1 rule, written before any test score)
def test_pf1_verdict_follows_the_frozen_rule():
    import pf1_verdict as pv
    assert pv.verdict({"a": 0.30, "b": 0.32, "c": 0.40})[0] == "supported"
    assert pv.verdict({"a": 0.30, "b": 0.3125, "c": 0.3250})[0] == "supported"                   # both steps 0.0125
    assert pv.verdict({"a": 0.30, "b": 0.305, "c": 0.40})[0] == "same order, below the meaningful gap"
    assert pv.verdict({"a": 0.30, "b": 0.40, "c": 0.405})[0] == "same order, below the meaningful gap"
    assert pv.verdict({"a": 0.30, "b": 0.30, "c": 0.40})[0] == "not supported"                   # a step of 0
    assert pv.verdict({"a": 0.30, "b": 0.40, "c": 0.35})[0] == "not supported"
    v, ba, cb = pv.verdict({"a": 0.25, "b": 0.5, "c": 1.0})
    assert v == "supported" and ba == 0.25 and cb == 0.5


def test_pf1_reads_the_one_split_of_an_evalai_result():
    import pf1_verdict as pv
    m = {"Held Out R2 Mean": 0.4, "Held Out R2 Std.": 0.1}
    assert pv.split_metrics({"test_split_m2": m}) == ("test_split_m2", m)
    assert pv.split_metrics([{"test_split_m2": m}]) == ("test_split_m2", m)
    with pytest.raises(ValueError):
        pv.split_metrics({"x": m, "y": m})


def test_pf1_is_not_evaluable_without_a_score_for_a_pf1_arm():
    import pf1_verdict as pv
    def arm(r2):
        return {"held_out_r2_mean": r2}
    assert pv.pf1({"a": arm(0.1), "b": arm(0.2), "c": arm(None), "d": arm(0.5)})[0].startswith("not evaluable")
    assert pv.pf1({"a": arm(0.1), "b": arm(0.2), "c": arm(0.3), "d": arm(None)})[0] == "supported"   # d never decides
    rec = {"submission": 1, "status": "failed", "result": None}
    assert pv.metrics_row(rec)["held_out_r2_mean"] is None
