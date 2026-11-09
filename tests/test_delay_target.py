"""Tests for H6 (experiments/delay_target.py) and the per-area unit sets
(experiments/unit_sets.py). Known answers and synthetic data; the real session is read
only for its trial timing and unit rates (no decoder is trained on it).

Usage:  python -m pytest tests/test_delay_target.py -v -s
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import bootstrap
import delay_target as h6
import template_baseline as template
import unit_sets
from data import get_session, list_sessions


@pytest.fixture(scope="module")
def session():
    return get_session(list_sessions().path[0])


def test_primary_window_bounds_on_real_trials(session):
    """Every window bin starts at or after target onset + 200 ms and lies before the go
    bin; the bin just before the window starts too early; no window is empty."""
    table = template.trial_table(session)
    win = h6.windows(session, table, h6.WINDOW_OFFSET_S)
    starts = session["t"] - session["bin_size"] / 2
    lengths = []
    for trial_id, bins in win.items():
        onset = session["trials"].loc[trial_id, "target_on_time"]
        assert len(bins) > 0
        assert starts[bins[0]] >= onset + h6.WINDOW_OFFSET_S - 1e-9
        assert starts[bins[0] - 1] < onset + h6.WINDOW_OFFSET_S
        assert bins[-1] == table[trial_id]["go_bin"] - 1
        assert np.all(session["trial_ids"][bins] == trial_id)
        lengths.append(len(bins))
    print(f"\nprimary windows: {len(win)} trials, {min(lengths)}-{max(lengths)} bins")


def test_mean_rates_known_answer():
    spikes = np.zeros((10, 3))
    spikes[2:5, 1] = [1, 2, 3]
    rates = h6.mean_rates(spikes, 0.02, {7: np.arange(2, 5)}, [7], np.array([1, 2]))
    assert np.allclose(rates, [[2 / 0.02, 0.0]])


def test_accuracy_ci_known_answers():
    counts = bootstrap.resample_counts(20, 500)
    point, (low, high) = h6.accuracy_ci([np.ones(20)], counts)
    assert point == 1.0 and low == 1.0 and high == 1.0
    correct = [np.r_[np.ones(10), np.zeros(10)], np.r_[np.ones(15), np.zeros(5)]]
    point, (low, high) = h6.accuracy_ci(correct, counts)
    assert np.isclose(point, 0.625) and low < 0.625 < high


def test_area_effect_known_answers():
    # One seed: d = mean(0.5, 0.6, 0.7) - 0.4 = 0.2; var_draws = 0.01; SE = sqrt(0.01 / 3).
    effect, se = h6.area_effect(np.array([[0.5, 0.6, 0.7]]), np.array([0.4]))
    assert np.isclose(effect, 0.2) and np.isclose(se, np.sqrt(0.01 / 3))
    # Two seeds: d = (0.2, 0.0); var_draws = mean(0.01, 0.01); var_seeds = 0.02;
    # SE = sqrt(0.01 / 3 + 0.02 / 2).
    effect, se = h6.area_effect(np.array([[0.5, 0.6, 0.7], [0.4, 0.5, 0.6]]), np.array([0.4, 0.5]))
    assert np.isclose(effect, 0.1) and np.isclose(se, np.sqrt(0.01 / 3 + 0.02 / 2))


def test_logistic_c_is_chosen_on_validation():
    """The returned C maximizes validation accuracy (ties to the smaller C)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(160, 20))
    y = (X[:, 0] > 0).astype(int) + 2 * (X[:, 1] > 0)
    Xtr, ytr, Xva, yva = X[:100], y[:100], X[100:], y[100:]
    _, c = h6.fit_logistic(Xtr, ytr, Xva, yva, Xva)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    scores = [(h6.make_logistic(k).fit((Xtr - mu) / sd, ytr).predict((Xva - mu) / sd) == yva).mean()
              for k in h6.C_GRID]
    assert c == h6.C_GRID[int(np.argmax(scores))]


def test_gru_reads_the_last_real_bin_not_padding():
    """The class is written only in each sequence's LAST bin, and sequences differ in
    length, so padding follows the informative bin in shorter sequences. A classifier
    that read the padded end would fail; one that reads the last real bin learns it."""
    rng = np.random.default_rng(1)

    def make(n):
        seqs, labels = [], []
        for _ in range(n):
            label = int(rng.integers(h6.N_CLASSES))
            seq = rng.normal(0, 0.1, size=(int(rng.integers(5, 30)), h6.N_CLASSES)).astype(np.float32)
            seq[-1, label] += 3.0
            seqs.append(seq)
            labels.append(label)
        return seqs, np.array(labels)

    train, y_train = make(400)
    val, y_val = make(100)
    test, y_test = make(200)
    fitted = h6.fit_gru(train, y_train, val, y_val, hidden=16, seed=0)
    accuracy = (h6.predict_gru(fitted, test) == y_test).mean()
    print(f"\nlast-bin task accuracy {accuracy:.3f}")
    assert accuracy > 0.9


def test_unit_sets_on_real_rates(session):
    sets = unit_sets.unit_sets(session)
    m1 = set(sets["M1"].tolist())
    assert len(m1) == unit_sets.SET_SIZE
    for draw in sets["pmd_matched"] + sets["pmd_unmatched"]:
        assert len(draw) == unit_sets.SET_SIZE and len(set(draw.tolist())) == unit_sets.SET_SIZE
        assert not (set(draw.tolist()) & m1)
        assert np.all(np.asarray(session["unit_array"])[draw] == "PMd")
    again = unit_sets.unit_sets(session)
    assert all(np.array_equal(a, b) for a, b in zip(sets["pmd_matched"], again["pmd_matched"]))
    print(f"\nKS (log rate, M1 vs draw): matched mean {np.mean(sets['ks_matched']):.3f}, "
          f"unmatched mean {np.mean(sets['ks_unmatched']):.3f}")
    assert np.mean(sets["ks_matched"]) < np.mean(sets["ks_unmatched"])


def test_rate_matching_picks_among_the_nearest_unused():
    """Toy rates: each M1 unit's pick must be one of the MATCH_POOL unused PMd units
    nearest in log rate at its turn (replayed with the same random order)."""
    rates = np.exp(np.linspace(0, 3, 20))
    m1, pmd = np.arange(0, 20, 4), np.setdiff1d(np.arange(20), np.arange(0, 20, 4))
    draw = unit_sets.rate_matched_draws(m1, pmd, rates, n_draws=1, seed=5)[0]
    rng = np.random.default_rng(5)
    unused = list(pmd)
    picks = []
    for unit in rng.permutation(m1):
        nearest = sorted(unused, key=lambda c: (abs(np.log(rates[c]) - np.log(rates[unit])), c))[:unit_sets.MATCH_POOL]
        pick = nearest[rng.integers(len(nearest))]
        assert pick in nearest
        picks.append(pick)
        unused.remove(pick)
    assert np.array_equal(np.sort(picks), draw)


def test_paired_area_effect_known_answers():
    # One seed: e = PMd - M1 = (0.1, 0.2, 0.3); effect 0.2; SE = sqrt(0.01 / 3).
    effect, se = h6.paired_area_effect(np.array([[0.5, 0.6, 0.7]]), np.array([[0.4, 0.4, 0.4]]))
    assert np.isclose(effect, 0.2) and np.isclose(se, np.sqrt(0.01 / 3))
    # Two seeds: e = (0.1, 0.2, 0.3) and (-0.1, 0.0, 0.1); d = (0.2, 0.0);
    # var_draws = mean(0.01, 0.01); var_seeds = 0.02; SE = sqrt(0.01 / 3 + 0.02 / 2).
    effect, se = h6.paired_area_effect(np.array([[0.5, 0.6, 0.7], [0.4, 0.5, 0.6]]),
                                       np.array([[0.4, 0.4, 0.4], [0.5, 0.5, 0.5]]))
    assert np.isclose(effect, 0.1) and np.isclose(se, np.sqrt(0.01 / 3 + 0.02 / 2))


def test_symmetric_thinning_on_real_pairs(session):
    """In each pair the slower unit is untouched and the faster unit's training-bin rate
    falls to its partner's (within binomial noise); counts never grow; seeds are
    THINNING_SEED_BASE + draw, so draws differ and each draw is reproducible."""
    from common import split_trials
    sets = unit_sets.unit_sets(session)
    train = split_trials(session["trial_ids"])[0]
    spikes, rates, bin_size = session["spikes"], sets["rates"], session["bin_size"]
    n_train = int(train.sum())
    pmd_faster = 0
    for j in [0, 1]:
        pairs = sets["pairs"][j]
        m1_counts, pmd_counts = unit_sets.thinned_spikes(spikes, pairs, rates, j)
        assert np.all(m1_counts <= spikes[:, pairs[:, 0]]) and np.all(pmd_counts <= spikes[:, pairs[:, 1]])
        for k, (m1_unit, pmd_unit) in enumerate(pairs):
            slow, fast = (m1_counts[:, k], pmd_counts[:, k]) if rates[m1_unit] < rates[pmd_unit] else (pmd_counts[:, k], m1_counts[:, k])
            slow_unit = m1_unit if rates[m1_unit] < rates[pmd_unit] else pmd_unit
            pmd_faster += int(rates[pmd_unit] > rates[m1_unit])
            assert np.array_equal(slow, spikes[:, slow_unit])                    # untouched
            target_rate = min(rates[m1_unit], rates[pmd_unit])
            thinned_rate = fast[train].mean() / bin_size
            noise = np.sqrt(target_rate * bin_size / n_train) / bin_size          # ~Poisson SE of the mean
            assert abs(thinned_rate - target_rate) < 6 * noise + 1e-9
        again = unit_sets.thinned_spikes(spikes, pairs, rates, j)
        assert np.array_equal(again[0], m1_counts) and np.array_equal(again[1], pmd_counts)
    assert unit_sets.thinning_seed(3) == unit_sets.THINNING_SEED_BASE + 3
    pairs = sets["pairs"][0]
    a = unit_sets.thinned_spikes(spikes, pairs, rates, 0)[0]
    b = unit_sets.thinned_spikes(spikes, pairs, rates, 1)[0]
    assert not np.array_equal(a, b)                                               # fresh seed per draw
    ks_after = [unit_sets.thinned_ks(spikes, train, bin_size, sets["pairs"][j], j) for j in range(len(sets["pairs"]))]
    print(f"\npairs with the PMd unit faster (draws 0-1): {pmd_faster}; KS before thinning "
          f"{np.mean(sets['ks_matched']):.3f}, after {np.mean(ks_after):.3f} (mean over draws)")
    assert pmd_faster > 0                                                         # symmetric case occurs
    assert np.mean(ks_after) < np.mean(sets["ks_matched"])


def test_rule10_extends_logistic_c_at_an_edge(monkeypatch):
    """Weak signal with many features: the strongest regularization (smallest C) wins on
    validation, so C sits at the lower edge and one extension (C / 10) is tried; it is
    adopted only with a gain of RULE10_MIN_GAIN. Spy on the C values scored."""
    tried = []
    real = h6.make_logistic
    monkeypatch.setattr(h6, "make_logistic", lambda c: tried.append(c) or real(c))
    monkeypatch.setattr(h6, "C_GRID", [1.0, 10.0])
    rng = np.random.default_rng(3)
    X = rng.normal(size=(120, 50))
    y = rng.integers(0, 8, size=120)
    _, c = h6.fit_logistic(X[:80], y[:80], X[80:], y[80:], X[80:])
    assert (0.1 in tried) or (100.0 in tried)                 # an extension was scored
    assert c in [0.1, 1.0, 10.0, 100.0]


def test_rule10_gru_extension_only_at_edges(monkeypatch):
    """choose_gru_size scores 2x the top size only when the top size wins, and adopts it
    only with a gain of RULE10_MIN_GAIN."""
    fake = {16: 0.5, 32: 0.6, 64: 0.7, 128: 0.705, 8: 0.1}
    monkeypatch.setattr(h6, "fit_gru", lambda a, b, c, d, h, seed: (None, None, None, fake[h]))
    size, scores = h6.choose_gru_size([], [], [], [])
    assert 128 in scores and size == 64                       # gain 0.005 < 0.01: not adopted
    fake[128] = 0.72
    size, _ = h6.choose_gru_size([], [], [], [])
    assert size == 128
    fake.update({16: 0.5, 32: 0.8, 64: 0.7})
    size, scores = h6.choose_gru_size([], [], [], [])
    assert size == 32 and 128 not in scores and 8 not in scores   # interior: no extension
