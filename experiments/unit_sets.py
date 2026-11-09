"""Equal-size per-area unit sets (backlog item 13's protocol, docs/specs/h3-per-area-protocol-v2.md;
reused by H6 Part 2, docs/specs/h6-delay-target-v2.md). No decoder is involved here.

  - Units: those passing the 0.5 Hz filter on the Experiment A training bins (34 M1 and
    66 PMd on day 0). Firing rates (training bins) define the rate matching.
  - M1 set: all 34 M1 units.
  - Rate-matched PMd draws (primary): N_DRAWS draws. For each draw the M1 units are visited
    in random order; each takes a PMd unit chosen uniformly among the MATCH_POOL unused PMd
    units nearest in log training-bin rate (ties broken by unit index). Fixed seed
    RATE_MATCHED_SEED; the draws are generated once and shared across decoders and seeds.
  - Each M1 unit and the PMd unit it took form a PAIR. Thinned sets (v2 primary): in each
    pair the faster unit (training-bin rate) is thinned to its partner's rate, every count
    c becoming Binomial(c, r_slow / r_fast), over the whole session; the seed is
    THINNING_SEED_BASE + draw index.
  - Unmatched PMd draws (secondary): N_DRAWS draws of 34 PMd units uniformly at random,
    seed UNMATCHED_SEED, unthinned.
Unit indices are into the session's full unit list (session["spikes"] columns), so the
sets do not depend on any later per-fold filter.
"""
import numpy as np
from scipy.stats import ks_2samp

from common import split_trials
from decoders import active_units

N_DRAWS = 10
SET_SIZE = 34
MATCH_POOL = 3
RATE_MATCHED_SEED = 13
UNMATCHED_SEED = 1313
THINNING_SEED_BASE = 2000
MIN_RATE_HZ = 0.5


def experiment_a_units(session):
    """(m1, pmd, rates): session unit indices of the filtered M1 and PMd units, and every
    unit's training-bin firing rate in Hz [n_units]."""
    train, _, _ = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], MIN_RATE_HZ)
    rates = session["spikes"][train].mean(0) / session["bin_size"]
    areas = np.asarray(session["unit_array"])
    m1 = np.flatnonzero(keep & (areas == "M1"))
    pmd = np.flatnonzero(keep & (areas == "PMd"))
    return m1, pmd, rates


def rate_matched_pairs(m1, pmd, rates, n_draws=N_DRAWS, seed=RATE_MATCHED_SEED, pool=MATCH_POOL):
    """List of n_draws int arrays [len(m1), 2] of (M1 unit, PMd partner), sorted by M1 unit."""
    rng = np.random.default_rng(seed)
    log_rate = np.log(rates)
    draws = []
    for _ in range(n_draws):
        unused = list(pmd)
        pairs = []
        for unit in rng.permutation(m1):
            nearest = sorted(unused, key=lambda c: (abs(log_rate[c] - log_rate[unit]), c))[:pool]
            pick = nearest[rng.integers(len(nearest))]
            pairs.append((unit, pick))
            unused.remove(pick)
        draws.append(np.array(sorted(pairs)))
    return draws


def rate_matched_draws(m1, pmd, rates, n_draws=N_DRAWS, seed=RATE_MATCHED_SEED, pool=MATCH_POOL):
    """List of n_draws sorted arrays of the PMd units in each draw's pairs."""
    return [np.sort(pairs[:, 1]) for pairs in rate_matched_pairs(m1, pmd, rates, n_draws, seed, pool)]


def thinning_seed(draw):
    return THINNING_SEED_BASE + draw


def thinned_spikes(spikes, pairs, rates, draw):
    """(m1_counts, pmd_counts) [T, n_pairs] for one draw: each pair's faster unit thinned to
    its partner's training-bin rate (Binomial(c, r_slow / r_fast) per bin, seed
    thinning_seed(draw)); the slower unit is returned unchanged. Columns follow pairs."""
    rng = np.random.default_rng(thinning_seed(draw))
    m1_counts = spikes[:, pairs[:, 0]].astype(np.int64).copy()
    pmd_counts = spikes[:, pairs[:, 1]].astype(np.int64).copy()
    for k, (m1_unit, pmd_unit) in enumerate(pairs):
        r_m1, r_pmd = rates[m1_unit], rates[pmd_unit]
        if r_m1 > r_pmd:
            m1_counts[:, k] = rng.binomial(m1_counts[:, k], r_pmd / r_m1)
        elif r_pmd > r_m1:
            pmd_counts[:, k] = rng.binomial(pmd_counts[:, k], r_m1 / r_pmd)
    return m1_counts.astype(np.float32), pmd_counts.astype(np.float32)


def unmatched_draws(pmd, size=SET_SIZE, n_draws=N_DRAWS, seed=UNMATCHED_SEED):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(pmd, size=size, replace=False)) for _ in range(n_draws)]


def unit_sets(session):
    """{"M1": array, "pairs": [[34, 2] arrays], "pmd_matched": [arrays], "pmd_unmatched":
    [arrays], "rates": [n], "ks_matched" / "ks_unmatched": [KS statistic of log rate, M1 vs
    each draw, before thinning]}."""
    m1, pmd, rates = experiment_a_units(session)
    if len(m1) != SET_SIZE:
        raise ValueError(f"expected {SET_SIZE} M1 units, found {len(m1)}")
    pairs = rate_matched_pairs(m1, pmd, rates)
    matched = [np.sort(p[:, 1]) for p in pairs]
    unmatched = unmatched_draws(pmd)
    ks = lambda draws: [float(ks_2samp(np.log(rates[m1]), np.log(rates[d])).statistic) for d in draws]
    return {"M1": m1, "pairs": pairs, "pmd_matched": matched, "pmd_unmatched": unmatched, "rates": rates,
            "ks_matched": ks(matched), "ks_unmatched": ks(unmatched)}


def thinned_ks(spikes, train, bin_size, pairs, draw):
    """KS statistic of log training-bin rate, thinned M1 vs thinned PMd, for one draw
    (zero-rate units after thinning are given a floor of 1e-3 Hz for the log)."""
    m1_counts, pmd_counts = thinned_spikes(spikes, pairs, spikes[train].mean(0) / bin_size, draw)
    floor = lambda r: np.log(np.maximum(r, 1e-3))
    return float(ks_2samp(floor(m1_counts[train].mean(0) / bin_size),
                          floor(pmd_counts[train].mean(0) / bin_size)).statistic)
