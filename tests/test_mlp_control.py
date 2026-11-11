"""Known-answer tests for the item 10 MLP control (experiments/mlp_control.py; spec
docs/specs/mlp-control-v1.md), plus mutants the tests must catch."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import mlp_control as P
from decoders import lagged

rng = np.random.default_rng(0)


def test_batch_stack_is_wieners_lag_stack():
    X = rng.normal(size=(300, 5)).astype(np.float32)
    rows = np.array([0, 3, 39, 40, 299])
    m = P.MLPDecoder(n_lags=40)
    assert np.array_equal(m.stack(X, rows), lagged(X, 40, rows))


def test_standardization_uses_training_rows_only():
    X = rng.normal(size=(400, 3)).astype(np.float32)
    X[200:] += 10.0                                       # held-out rows are very different
    m = P.MLPDecoder(n_lags=2)
    rows = np.arange(5, 200)
    mu, sd = m.standardization(X, rows, block=37)
    Z = lagged(X, 2, rows)
    assert np.allclose(mu, Z.mean(0), atol=1e-5) and np.allclose(sd, Z.std(0) + 1e-6, atol=1e-5)
    # Mutant: statistics over all rows differ.
    assert not np.allclose(mu, lagged(X, 2, np.arange(400)).mean(0), atol=0.5)


def test_learns_a_linear_map():
    T, N = 3000, 6
    X = rng.normal(size=(T, N)).astype(np.float32)
    W = rng.normal(size=(N * 3, 2))
    y = (lagged(X, 3) @ W).astype(np.float32)
    train = np.zeros(T, bool); train[:2000] = True
    val = np.zeros(T, bool); val[2000:2500] = True
    m = P.MLPDecoder(hidden=64, n_lags=3, dropout=0.0, max_epochs=30, patience=5, seed=1).fit(X, y, train, val)
    assert m.val_r2 > 0.9


def test_reading_cases():
    assert P.reading((-0.01, -0.03, 0.01), (0.15, 0.10, 0.20)) == "mostly nonlinearity"
    assert P.reading((-0.18, -0.22, -0.14), (0.01, -0.02, 0.03)) == "mostly recurrence"
    assert P.reading((-0.08, -0.12, -0.04), (0.10, 0.06, 0.14)) == "both contribute"
    assert P.reading((0.0, -0.1, 0.1), (0.0, -0.1, 0.1)) == "unresolved"
    assert P.reading((0.05, 0.02, 0.08), (0.3, 0.2, 0.4)).startswith("outside")
