"""Known-answer tests for the item 10 MLP control (experiments/mlp_control.py; spec
docs/specs/mlp-control-v1.md), plus mutants the tests must catch."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import mlp_control as P
import mlp_decoder
from decoders import lagged

rng = np.random.default_rng(0)


def test_batch_stack_is_wieners_lag_stack():
    X = rng.normal(size=(300, 5)).astype(np.float32)
    rows = np.array([0, 3, 39, 40, 299])
    m = P.MLPDecoder(n_lags=40)
    assert np.array_equal(m.stack(X, rows), lagged(X, 40, rows))


def test_standardization_statistics_over_given_rows():
    X = rng.normal(size=(400, 3)).astype(np.float32)
    m = P.MLPDecoder(n_lags=2)
    rows = np.arange(5, 200)
    mu, sd = m.standardization(X, rows, block=37)
    Z = lagged(X, 2, rows)
    assert np.allclose(mu, Z.mean(0), atol=1e-5) and np.allclose(sd, Z.std(0) + 1e-6, atol=1e-5)


def fitted_on_shifted_heldout_rows(decoder_class):
    """Fit on data whose validation and held-out rows are shifted by +10; return the model and the
    training-row statistics of the lag stack."""
    T = 600
    data_rng = np.random.default_rng(3)
    X = data_rng.normal(size=(T, 3)).astype(np.float32)
    X[300:] += 10.0                                       # validation and held-out rows differ strongly
    y = data_rng.normal(size=(T, 2)).astype(np.float32)
    train = np.zeros(T, bool)
    train[:300] = True
    val = np.zeros(T, bool)
    val[300:400] = True
    m = decoder_class(hidden=8, n_lags=2, max_epochs=1, patience=1, seed=0).fit(X, y, train, val)
    Z = lagged(X, 2, np.flatnonzero(train))
    return m, Z.mean(0), Z.std(0) + 1e-6


def uses_training_rows_only(decoder_class):
    m, mu, sd = fitted_on_shifted_heldout_rows(decoder_class)
    return bool(np.allclose(m.mu, mu, atol=1e-4) and np.allclose(m.sd, sd, atol=1e-4))


def mutant_class(old, new):
    """MLPDecoder rebuilt from experiments/mlp_decoder.py with one line replaced (old must occur once)."""
    source = Path(mlp_decoder.__file__).read_text()
    assert source.count(old) == 1, old
    namespace = {"__name__": "mlp_decoder_mutant", "__file__": mlp_decoder.__file__}
    exec(compile(source.replace(old, new), "mlp_decoder_mutant", "exec"), namespace)
    return namespace["MLPDecoder"]


def test_fit_standardizes_on_training_rows_only():
    assert uses_training_rows_only(P.MLPDecoder)


def test_training_rows_check_catches_all_rows_mutants():
    # Mutant 1 (audit C7): fit() passes every row of the session.
    all_rows_in_fit = mutant_class("self.standardization(X, train_rows)",
                                   "self.standardization(X, np.arange(len(X)))")
    # Mutant 2: standardization() ignores the rows it is given.
    rows_ignored = mutant_class("for i in range(0, len(rows), block):",
                                "rows = np.arange(len(X))\n        for i in range(0, len(rows), block):")
    # Mutant 3: training and validation rows together.
    train_and_val = mutant_class("self.standardization(X, train_rows)",
                                 "self.standardization(X, np.flatnonzero(train | val))")
    for mutant in [all_rows_in_fit, rows_ignored, train_and_val]:
        assert not uses_training_rows_only(mutant)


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
