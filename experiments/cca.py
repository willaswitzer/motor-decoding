"""Held-out canonical correlation analysis (H8, docs/specs/h8-gru-latents-v1.md).

held_out_cca(X_fit, Y_fit, X_test, Y_test, dims): each side is reduced by PCA to `dims`
dimensions (PCA fit on the fitting rows), then CCA is fit on the fitting rows in closed form
(each side whitened with its own covariance plus a tiny ridge; canonical directions = the
singular vectors of the whitened cross-covariance); the canonical weights are applied to the
held-out rows and the correlation of each held-out variate pair is returned, in the fitted
order (descending in-sample correlation). Also returns the in-sample correlations, so the
inflation of in-sample CCA can be shown.
"""
import numpy as np

RIDGE = 1e-6


def _pca(fit, dims):
    mu = fit.mean(0)
    _, _, Vt = np.linalg.svd(fit - mu, full_matrices=False)
    return mu, Vt[:dims].T


def _inv_sqrt(C):
    values, vectors = np.linalg.eigh(C)
    return vectors @ np.diag(1.0 / np.sqrt(np.maximum(values, 1e-12))) @ vectors.T


def held_out_cca(X_fit, Y_fit, X_test, Y_test, dims):
    mx, Px = _pca(X_fit, min(dims, X_fit.shape[1]))
    my, Py = _pca(Y_fit, min(dims, Y_fit.shape[1]))
    a_fit, b_fit = (X_fit - mx) @ Px, (Y_fit - my) @ Py
    a_test, b_test = (X_test - mx) @ Px, (Y_test - my) @ Py
    ca, cb = a_fit.mean(0), b_fit.mean(0)
    a_fit, b_fit, a_test, b_test = a_fit - ca, b_fit - cb, a_test - ca, b_test - cb
    n = len(a_fit)
    Caa = a_fit.T @ a_fit / n + RIDGE * np.eye(a_fit.shape[1])
    Cbb = b_fit.T @ b_fit / n + RIDGE * np.eye(b_fit.shape[1])
    Cab = a_fit.T @ b_fit / n
    Wa, Wb = _inv_sqrt(Caa), _inv_sqrt(Cbb)
    U, s, Vt = np.linalg.svd(Wa @ Cab @ Wb)
    k = len(s)
    A, B = Wa @ U[:, :k], Wb @ Vt[:k].T
    u, v = a_test @ A, b_test @ B
    held = np.array([np.corrcoef(u[:, i], v[:, i])[0, 1] for i in range(k)])
    return held, s[:k]


def variates(X_fit, Y_fit, X_test, Y_test, dims):
    """Held-out canonical variates (u, v) [n_test, k], for pooling across folds."""
    mx, Px = _pca(X_fit, min(dims, X_fit.shape[1]))
    my, Py = _pca(Y_fit, min(dims, Y_fit.shape[1]))
    a_fit, b_fit = (X_fit - mx) @ Px, (Y_fit - my) @ Py
    ca, cb = a_fit.mean(0), b_fit.mean(0)
    a_fit, b_fit = a_fit - ca, b_fit - cb
    n = len(a_fit)
    Wa = _inv_sqrt(a_fit.T @ a_fit / n + RIDGE * np.eye(a_fit.shape[1]))
    Wb = _inv_sqrt(b_fit.T @ b_fit / n + RIDGE * np.eye(b_fit.shape[1]))
    U, s, Vt = np.linalg.svd(Wa @ (a_fit.T @ b_fit / n) @ Wb)
    k = len(s)
    return ((X_test - mx) @ Px - ca) @ (Wa @ U[:, :k]), ((Y_test - my) @ Py - cb) @ (Wb @ Vt[:k].T)
