"""Known-answer and boundary tests for the functions that decide the phase-2 readings (audit
2026-11-11, finding M1), written from the rule text of each frozen spec:

- `impulse_response.decide`     docs/specs/impulse-response-v1.md, "Decision rule"
- `dropout_mechanism.decide`    docs/specs/dropout-mechanism-v1.md, "Decision rule"
- `replication_retrain.joint` and `summarize`   docs/specs/replication-retrain-v1.md, "Replication criterion"
- `electrode_loss_joint_ci.intervals`           checks/electrode_loss_joint_ci.py (item 16 follow-up)

The two `decide` functions share one rule: Part A (every rate: trial-bootstrap CI of the seed-paired
difference above 0 AND mean difference above 2·SE over seeds), Part B (slope over rate, same two
criteria); supported = A and B; partly supported = A at one rate or more, or B, but not both;
not supported = neither. Each case below fixes the per-seed point values and the bootstrap arrays by
hand, so every criterion's outcome is known before the function runs.

Bootstrap arrays: boot[label][seed] = point[label][seed] + spread[label] * z, with z evenly spaced on
[-1, 1]. With spread 0 the CI of any difference is the point difference itself.

Usage:  python -m pytest tests/test_phase2_verdicts.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "checks"))
sys.path.insert(0, str(REPO))
import bootstrap
import dropout_mechanism as mechanism
import electrode_loss_joint_ci as electrode_ci
import impulse_response as impulse
import replication_retrain as replication

B = 2000
Z = np.linspace(-1.0, 1.0, B)
SEEDS = [1, 2, 3, 4, 5]
DROPOUT_LABELS = ["GRU+dropout0.25", "GRU+dropout", "GRU+dropout0.75", "GRU+dropout0.9"]
RATE = {"GRU": 0.0, "GRU+dropout0.25": 0.25, "GRU+dropout": 0.5, "GRU+dropout0.75": 0.75, "GRU+dropout0.9": 0.9}
PLAIN = [10.0, 11.0, 9.0, 10.0, 10.0]


def test_constants_match_the_specs():
    assert impulse.RATES == RATE and mechanism.RATES == RATE
    assert impulse.SEEDS == SEEDS and mechanism.SEEDS == SEEDS


def case(diffs_by_label, spread_by_label=None):
    """point[label][seed] = PLAIN[seed] + diffs_by_label[label][seed]; boot as in the module docstring."""
    spread_by_label = spread_by_label or {}
    point, boot = {}, {}
    for label in RATE:
        diffs = [0.0] * 5
        if label != "GRU":
            diffs = diffs_by_label[label]
        point[label], boot[label] = {}, {}
        for i, s in enumerate(SEEDS):
            point[label][s] = PLAIN[i] + diffs[i]
            boot[label][s] = point[label][s] + spread_by_label.get(label, 0.0) * Z
    return point, boot


def same_for_every_rate(diffs):
    out = {}
    for label in DROPOUT_LABELS:
        out[label] = list(diffs)
    return out


def rising(per_unit_rate, jitter=(0.0, 0.5, -0.5, 0.2, -0.2)):
    out = {}
    for label in DROPOUT_LABELS:
        out[label] = [per_unit_rate * RATE[label] + j for j in jitter]
    return out


def no_censoring():
    out = {}
    for label in RATE:
        out[label] = {}
        for s in SEEDS:
            out[label][s] = False
    return out


def run_impulse(point, boot, censored=None):
    return impulse.decide(boot, point, censored or no_censoring())


def run_mechanism(point, boot):
    return mechanism.decide(boot, point)


DECIDERS = [pytest.param(run_impulse, id="impulse"), pytest.param(run_mechanism, id="mechanism")]

# The audit's S3 data: paired differences with a positive mean (4.8) but a seed SD so large that
# 2·SE = 9.108 exceeds it. The CI, with no spread, is [4.8, 4.8], above 0.
NOISY = [10.0, -5.0, 20.0, -2.0, 1.0]


@pytest.mark.parametrize("decide", DECIDERS)
def test_supported_when_every_rate_and_the_slope_pass_both_criteria(decide):
    res = decide(*case(rising(20.0)))
    assert all(res["part_A"][label]["passes"] for label in DROPOUT_LABELS)
    assert res["part_B"]["passes"]
    assert res["reading"] == "supported"


@pytest.mark.parametrize("decide", DECIDERS)
def test_ci_above_zero_but_mean_below_two_se_fails(decide):
    """Spec: both (i) and (ii) must hold. An `and` -> `or` slip would call this supported."""
    res = decide(*case(same_for_every_rate(NOISY)))
    for label in DROPOUT_LABELS:
        a = res["part_A"][label]
        assert a["trial_ci"][0] > 0                        # (i) holds
        assert a["mean_diff"] == pytest.approx(4.8)
        assert a["two_se"] == pytest.approx(2 * np.sqrt(414.8 / 4) / np.sqrt(5))   # SD of NOISY = sqrt(414.8 / 4)
        assert not a["passes"]                             # (ii) fails, so the rate fails
    assert res["part_B"]["trial_ci"][0] > 0                # B: the step at rate 0 gives a positive slope
    assert not res["part_B"]["passes"]                     # but its seed criterion fails
    assert res["reading"] == "not supported"


@pytest.mark.parametrize("decide", DECIDERS)
def test_mean_above_two_se_but_ci_including_zero_fails(decide):
    """The converse boundary: (ii) holds and (i) fails."""
    spread = {}
    for label in DROPOUT_LABELS:
        spread[label] = 50.0
    res = decide(*case(rising(20.0), spread))
    for label in DROPOUT_LABELS:
        a = res["part_A"][label]
        assert a["mean_diff"] > a["two_se"]                # (ii) holds
        assert a["trial_ci"][0] <= 0                       # (i) fails
        assert not a["passes"]
    assert not res["part_B"]["passes"]
    assert res["reading"] == "not supported"


@pytest.mark.parametrize("decide", DECIDERS)
def test_partly_supported_when_one_rate_passes(decide):
    diffs = same_for_every_rate([0.0, 0.5, -0.5, 0.2, -0.2])
    diffs["GRU+dropout0.9"] = [30.0, 30.5, 29.5, 30.2, 29.8]
    res = decide(*case(diffs))
    assert res["part_A"]["GRU+dropout0.9"]["passes"]
    assert not res["part_A"]["GRU+dropout0.25"]["passes"]
    assert res["reading"] == "partly supported"


@pytest.mark.parametrize("decide", DECIDERS)
def test_partly_supported_when_only_the_slope_passes(decide):
    """diff(rate r, seed s) = 3.7 r + m_s with m = [5, -5, 3, -3, 0]: at every rate the mean difference
    (at most 3.33) is below 2·SE (3.69), so A fails; the seed slopes are 3.7 + 0.9 m_s, whose mean 3.7
    exceeds their 2·SE (3.32), so B holds."""
    m = [5.0, -5.0, 3.0, -3.0, 0.0]
    diffs = {}
    for label in DROPOUT_LABELS:
        diffs[label] = [3.7 * RATE[label] + m_s for m_s in m]
    res = decide(*case(diffs))
    for label in DROPOUT_LABELS:
        assert not res["part_A"][label]["passes"]
    assert res["part_B"]["passes"]
    assert res["reading"] == "partly supported"


@pytest.mark.parametrize("decide", DECIDERS)
def test_not_supported_when_nothing_differs(decide):
    res = decide(*case(same_for_every_rate([0.0, 0.5, -0.5, 0.2, -0.2])))
    assert res["reading"] == "not supported"


def test_impulse_inconclusive_needs_two_censored_plain_seeds():
    point, boot = case(rising(20.0))
    censored = no_censoring()
    censored["GRU"][1] = True
    assert run_impulse(point, boot, censored)["reading"] == "supported"      # 1 censored plain seed
    censored["GRU"][2] = True
    res = run_impulse(point, boot, censored)
    assert res["plain_censored_seeds"] == 2
    assert res["reading"] == "inconclusive"


def test_impulse_censored_dropout_models_do_not_make_it_inconclusive():
    point, boot = case(rising(20.0))
    censored = no_censoring()
    for s in SEEDS:
        censored["GRU+dropout0.9"][s] = True
    res = run_impulse(point, boot, censored)
    assert res["part_A"]["GRU+dropout0.9"]["censored_dropout_seeds"] == 5
    assert res["reading"] == "supported"


# ----------------------------------------------------------------------------- joint intervals

N_TRIALS = 6
BINS_PER_TRIAL = 20
TRIAL_BINS = [np.arange(k * BINS_PER_TRIAL, (k + 1) * BINS_PER_TRIAL) for k in range(N_TRIALS)]
_data = np.random.default_rng(11)
Y = _data.normal(size=(N_TRIALS * BINS_PER_TRIAL, 2))
E = _data.normal(size=(N_TRIALS * BINS_PER_TRIAL, 2))


def stats_with_error(trial_scales):
    """Trial statistics of a prediction y + scale_k * e, with one error scale per trial (so R² varies
    by trial, and a model's R² depends on which trials a resample draws)."""
    scale = np.repeat(np.asarray(trial_scales, float), BINS_PER_TRIAL)[:, None]
    return bootstrap.trial_stats(Y, Y + scale * E, TRIAL_BINS)


def explicit_joint(diff, resample):
    """Reference for the joint interval's resamples, by loops: in trial resample b, average over seeds
    and over the draws that draw resample b picks, using trial resample b for each."""
    S, K, n_b = diff.shape
    out = np.zeros(n_b)
    for b in range(n_b):
        total = 0.0
        for s in range(S):
            for j in range(K):
                total += diff[s, resample[b, j], b]
        out[b] = total / (S * K)
    return out


def test_replication_joint_pairs_each_trial_resample_with_its_draw_resample():
    rng = np.random.default_rng(5)
    seeds, draws = [1, 2], [0, 1, 2]
    stats = {}
    for s in seeds:
        for k in draws:
            stats[("a", s, k)] = stats_with_error(rng.uniform(0.2, 1.5, N_TRIALS))
            stats[("b", s, k)] = stats_with_error(rng.uniform(0.2, 1.5, N_TRIALS))
    point, per_resample, diff = replication.joint(stats, N_TRIALS, lambda s, k: ("a", s, k),
                                                  lambda s, k: ("b", s, k), seeds, draws)
    counts = bootstrap.resample_counts(N_TRIALS, bootstrap.N_RESAMPLES)
    for i, s in enumerate(seeds):
        for j, k in enumerate(draws):
            expected = bootstrap.r2_from_counts(stats[("a", s, k)], counts) - bootstrap.r2_from_counts(stats[("b", s, k)], counts)
            assert np.allclose(diff[i, j], expected)
    resample = np.random.default_rng(bootstrap.RESAMPLE_SEED + 2).integers(0, len(draws), size=(bootstrap.N_RESAMPLES, len(draws)))
    assert np.allclose(per_resample, explicit_joint(diff, resample), atol=1e-12)
    # The test data can tell the paired interval from an unpaired one (each draw resample with
    # every trial resample), so a pairing slip changes the result.
    unpaired = diff[:, resample].mean((0, 2)).mean(-1)
    assert not np.allclose(per_resample, unpaired, atol=1e-3)


def test_electrode_intervals_pair_each_trial_resample_with_its_draw_resample():
    rng = np.random.default_rng(6)
    seeds = [1, 2]
    stats = {}
    for s in seeds:
        for k in range(electrode_ci.E.N_DRAWS):
            for arm in ["electrode", "matched unit"]:
                stats[("all units", arm, "GRU", s, k, "dropout zeroed")] = stats_with_error(rng.uniform(0.2, 1.5, N_TRIALS))
    counts = bootstrap.resample_counts(N_TRIALS, B)
    draw_resample = np.random.default_rng(3).integers(0, electrode_ci.E.N_DRAWS, size=(B, electrode_ci.E.N_DRAWS))
    point, trial_only, joint = electrode_ci.intervals(stats, counts, draw_resample, "all units", "GRU",
                                                      "dropout zeroed", seeds)
    once = np.ones((1, N_TRIALS))
    diff = np.zeros((len(seeds), electrode_ci.E.N_DRAWS, B))
    point_sum = 0.0
    for i, s in enumerate(seeds):
        for k in range(electrode_ci.E.N_DRAWS):
            a = stats[("all units", "electrode", "GRU", s, k, "dropout zeroed")]
            b = stats[("all units", "matched unit", "GRU", s, k, "dropout zeroed")]
            diff[i, k] = bootstrap.r2_from_counts(a, counts) - bootstrap.r2_from_counts(b, counts)
            point_sum += bootstrap.r2_from_counts(a, once)[0] - bootstrap.r2_from_counts(b, once)[0]
    assert point == pytest.approx(point_sum / diff[:, :, 0].size)
    assert trial_only == pytest.approx(bootstrap.percentile_ci(diff.mean((0, 1))))
    assert joint == pytest.approx(bootstrap.percentile_ci(explicit_joint(diff, draw_resample)))


# ----------------------------------------------------------------------------- replication verdict

QUALITY = {"retrained": 0.3, "dropout zeroed": 0.5, "imputed": 0.7, "zeroed": 0.8}   # error scale: lower is better


def replication_stats(overrides=None):
    """Every key `summarize` reads for one replication monkey ("sub-C"): deep decoders (all units),
    the rule-13 GRU, and the linear decoders' retrained and zeroed arms. Error scales from QUALITY, with
    (variant, decoder, condition) -> scale overrides. The same error per trial in every arm, so each
    difference has one sign in every resample."""
    overrides = overrides or {}
    stats = {}
    arms = []
    for label in replication.DEEP:
        arms.append((replication.ALL, label, replication.SEEDS))
    arms.append((replication.RULE13, "GRU", replication.SEEDS))
    for label in ["Wiener", "Kalman"]:
        arms.append((replication.ALL, label, [0]))
    for variant, label, seeds in arms:
        for cond, scale in QUALITY.items():
            scale = overrides.get((variant, label, cond), scale)
            for s in seeds:
                for k in range(replication.h1.N_DRAWS):
                    stats[("sub-C", variant, label, s, k, cond)] = stats_with_error([scale] * N_TRIALS)
    return {"sub-C": stats}


def verdict(overrides=None):
    _, result = replication.summarize(replication_stats(overrides), {"sub-C": N_TRIALS})
    return result["sub-C"]


def test_replicates_when_both_differences_pass_for_both_deep_decoders():
    v = verdict()
    assert v["replicates"] and v["rule13_gru_ordering_holds"]


@pytest.mark.parametrize("label", ["GRU", "Transformer"])
@pytest.mark.parametrize("failing", ["retrained - dropout", "dropout - zeroed"])
def test_one_failing_difference_for_one_decoder_fails_the_replication(label, failing):
    """Spec: 'for both GRU and Transformer', each difference's joint interval above 0. A difference of
    exactly 0 (equal arms) has its interval at 0, not above it."""
    if failing == "retrained - dropout":
        override = {(replication.ALL, label, "retrained"): QUALITY["dropout zeroed"]}
    else:
        override = {(replication.ALL, label, "dropout zeroed"): QUALITY["zeroed"]}
    v = verdict(override)
    assert not v["replicates"]


def test_rule13_line_does_not_decide():
    v = verdict({(replication.RULE13, "GRU", "dropout zeroed"): QUALITY["zeroed"]})
    assert v["replicates"]
    assert not v["rule13_gru_ordering_holds"]
