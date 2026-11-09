"""Known-answer tests for experiments/cca.py (H8). Synthetic data only.

Usage:  python -m pytest tests/test_cca.py -v -s
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
import cca


def test_shared_latents_give_high_held_out_correlations():
    """X (256-d) and Y (20-d) are noisy linear maps of the same 6 latents: the top 6
    held-out canonical correlations are high, the rest low."""
    rng = np.random.default_rng(0)
    z = rng.standard_normal((6000, 6))
    X = np.tanh(z @ rng.standard_normal((6, 256)) * 0.3) + 0.1 * rng.standard_normal((6000, 256))
    Y = z @ rng.standard_normal((6, 20)) + 0.3 * rng.standard_normal((6000, 20))
    held, _ = cca.held_out_cca(X[:4000], Y[:4000], X[4000:], Y[4000:], 20)
    print(f"\nshared: top 6 held-out {np.round(held[:6], 3)}, 7th-8th {np.round(held[6:8], 3)}")
    assert held[:6].mean() > 0.8 and held[6:].mean() < 0.3


def test_independent_data_inflate_in_sample_but_not_held_out():
    """Independent X and Y: in-sample canonical correlations are inflated by
    dimensionality (few fitting rows), held-out ones are near zero."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 256))
    Y = rng.standard_normal((300, 20))
    held, in_sample = cca.held_out_cca(X[:150], Y[:150], X[150:], Y[150:], 20)
    print(f"\nindependent: in-sample top 6 mean {in_sample[:6].mean():.3f}, held-out {held[:6].mean():.3f}")
    assert in_sample[:6].mean() > 0.4 and abs(held[:6].mean()) < 0.2
