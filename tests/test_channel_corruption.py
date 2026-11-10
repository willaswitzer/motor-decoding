"""Known-answer tests for item 17's corruptions (experiments/channel_corruption.py; spec
docs/specs/channel-corruption-v1.md), on toy counts where the answer is known, plus mutants the
tests must catch."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_corruption as C
import channel_loss_random as h1
from decoders import causal_gaussian_smooth

T, N = 4000, 6
RNG = np.random.default_rng(0)
COUNTS = RNG.poisson([0.2, 0.5, 1.0, 2.0, 0.1, 3.0], size=(T, N)).astype(np.int64)
X = causal_gaussian_smooth(COUNTS, h1.SMOOTH_SD_BINS)
TRAIN = np.zeros(T, bool)
TRAIN[:2800] = True
SIGMA, Q99 = C.unit_stats(COUNTS, X, TRAIN)
COLS = np.array([1, 3, 4])
WINDOW = (3000, 3899)
L = int(np.ceil(4 * h1.SMOOTH_SD_BINS))


def run(kind, level, seed=1, clip=True, cols=COLS):
    out, partners = C.corrupt_counts(COUNTS, cols, kind, level, SIGMA, Q99, np.random.default_rng(seed), WINDOW, clip=clip)
    return out, partners


def untouched(out, cols=COLS):
    others = np.setdiff1d(np.arange(N), cols)
    return np.array_equal(out[:, others], COUNTS[:, others])


def test_gain_zero_is_zeroing_and_identities_are_clean():
    out, _ = run("gain", 0.0)
    Xc = C.corrupted_input(COUNTS, X, COLS, out)
    zeroed = X.copy()
    zeroed[:, COLS] = 0.0
    assert np.array_equal(Xc, zeroed)
    for kind, level in [("gain", 1.0), ("gaussian", 0.0), ("poisson", 0.0), ("drift", 0.0), ("cross-talk", 0.0)]:
        out, _ = run(kind, level)
        assert np.array_equal(C.corrupted_input(COUNTS, X, COLS, out), X), kind


def test_every_combo_leaves_other_units_and_is_non_negative():
    for kind, level in C.COMBOS:
        out, _ = run(kind, level)
        assert untouched(out), kind
        assert (out >= 0).all(), kind
        assert not np.array_equal(out[:, COLS], COUNTS[:, COLS]), kind


def test_mutant_no_clipping_is_caught():
    out, _ = run("gaussian", 2.0, clip=False)
    assert (out < 0).any()                               # the clipped version is tested non-negative above


def test_input_is_smoothed_from_corrupted_counts():
    out, _ = run("gaussian", 1.0)
    Xc = C.corrupted_input(COUNTS, X, COLS, out)
    assert np.array_equal(Xc[:, COLS], causal_gaussian_smooth(out[:, COLS], h1.SMOOTH_SD_BINS))
    # Mutant: noise added after smoothing (same noise on the smoothed input) is caught.
    noise = out[:, COLS] - COUNTS[:, COLS]
    mutant = X.copy()
    mutant[:, COLS] = np.maximum(X[:, COLS] + noise, 0)
    assert not np.allclose(mutant, Xc)


def test_stuck_high_is_q99_after_kernel():
    out, _ = run("stuck high", None)
    Xc = C.corrupted_input(COUNTS, X, COLS, out)
    assert np.allclose(Xc[L:, COLS], Q99[COLS], rtol=1e-6)


def test_sigma_and_q99_from_training_bins_only():
    shifted = COUNTS.copy()
    shifted[~TRAIN] *= 5                                 # test bins very different
    s, q = C.unit_stats(shifted, causal_gaussian_smooth(shifted, h1.SMOOTH_SD_BINS), TRAIN)
    assert np.allclose(s, COUNTS[TRAIN].std(0))
    # Mutant: sigma over all bins differs.
    assert not np.allclose(shifted.std(0), s)


def test_noise_sd_and_reproducibility():
    a, _ = run("gaussian", 1.0, seed=5, clip=False)
    b, _ = run("gaussian", 1.0, seed=5, clip=False)
    assert np.array_equal(a, b)                          # same seed, same noise (shared across decoders)
    added = (a - COUNTS)[:, COLS]
    assert np.allclose(added.std(0), SIGMA[COLS], rtol=0.06)
    p, _ = run("poisson", 1.0, seed=5)
    assert np.allclose((p - COUNTS)[:, COLS].std(0), SIGMA[COLS], rtol=0.08)


def test_cross_talk_partner_and_added_sd():
    for seed in range(50):
        out, partners = run("cross-talk", 1.0, seed=seed)
        assert (partners != COLS).all() and (partners >= 0).all() and (partners < N).all()
    out, partners = run("cross-talk", 2.0, seed=3)
    added = (out - COUNTS)[TRAIN][:, COLS]
    assert np.allclose(added.std(0), 2.0 * SIGMA[COLS], rtol=1e-9)


def test_drift_ramp():
    out, _ = run("drift", 2.0, clip=False)
    added = (out - COUNTS)[:, COLS]
    assert np.all(added[:WINDOW[0] + 1] == 0)
    assert np.allclose(np.abs(added[WINDOW[1]]), 2.0 * SIGMA[COLS])
    assert np.allclose(added[WINDOW[1]:], added[WINDOW[1]])


def test_corrupted_units_are_the_zeroed_draw_not_the_survivors():
    import channel_loss_retrain as R
    d = {"draws": {C.ALL: {0.5: [np.array([0, 2, 5])]}}, "pools": {C.ALL: np.arange(N)}}
    assert C.corrupted_units(d, C.ALL, 0.5, 0).tolist() == [0, 2, 5]
    # Mutant (the survivors) is a different set.
    assert R.survivors(d, C.ALL, 0.5, 0).tolist() != [0, 2, 5]


def test_combo_rng_differs_by_combo_and_reproduces():
    a = C.combo_rng(C.ALL, 0.5, 0, "gaussian", 1.0).random(3)
    assert np.array_equal(a, C.combo_rng(C.ALL, 0.5, 0, "gaussian", 1.0).random(3))
    assert not np.array_equal(a, C.combo_rng(C.ALL, 0.5, 1, "gaussian", 1.0).random(3))
    assert not np.array_equal(a, C.combo_rng(C.ALL, 0.5, 0, "poisson", 1.0).random(3))
