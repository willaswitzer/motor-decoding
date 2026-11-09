"""Population-dynamics tools for Experiment B (spec docs/specs/experiment-b-dynamics-v1.md,
B1 and B2): condition averages, soft normalization, PCA variance, jPCA, and tensor-maximum-
entropy (TME) surrogates. Pure functions; no data loading.

Tensor layout throughout: D [T times, N units, C conditions].

jPCA (Churchland et al. 2012, docs/library.md L10): the data are projected onto their top
k = 6 PCs, X [C, T, k]; the derivative is the difference between adjacent time points,
dX [C, T-1, k], regressed on X at the earlier point. M is the unconstrained least-squares
fit (dX = X M^T); M_skew the best skew-symmetric fit (solved as linear least squares on
its k(k-1)/2 free entries). R² = 1 - SSE / sum of squares of dX (about its mean). The jPC
plane is spanned by the real and imaginary parts of the eigenvector of M_skew with the
largest |imaginary eigenvalue|; its rotation frequency is that eigenvalue / 2π per bin.

TME (Elsayed & Cunningham 2017, L11): surrogate tensors S ~ N(0, Ψ) whose expected
second moments along each mode match the data's (Σ_T = Σ_{n,c} D D^T, Σ_N, Σ_C) and that
are otherwise maximum entropy. The solution has precision Ψ^-1 = (Q_T ⊗ Q_N ⊗ Q_C)
diag(L_T ⊕ L_N ⊕ L_C) (Q_T ⊗ Q_N ⊗ Q_C)^T, where Q_k are the eigenvectors of Σ_k and the
diagonal Lagrange multipliers L_k solve, for every mode k and eigen-index i,
Σ_{other indices} 1 / (L_T[t] + L_N[n] + L_C[c]) = σ_k[i] (the eigenvalue of Σ_k). They
are found by minimizing the convex dual Σ_k σ_k·L_k - Σ log(L_T ⊕ L_N ⊕ L_C).
Rank-deficient modes (zero variance along some directions, e.g. the condition mode after
the cross-condition mean is subtracted, or more units than time x condition samples): the
problem is solved on each mode's NONZERO-eigenvalue subspace (eigenvalues above
ZERO_TOL x the largest), and the surrogates have zero variance along the dropped
directions, as the data do. (An earlier version floored those eigenvalues instead; it
diverged or mismatched the moments on the real tensors, 2026-11-09.)
"""
import numpy as np
from scipy.optimize import minimize

K_JPCA = 6
SOFT_NORM_HZ = 5.0
ZERO_TOL = 1e-9


def soft_normalize(D, constant=SOFT_NORM_HZ):
    """D [T, N, C] rates (Hz) divided per unit by (its range over times and conditions +
    constant), then the cross-condition mean subtracted at every time and unit."""
    span = D.max(axis=(0, 2)) - D.min(axis=(0, 2))
    Z = D / (span + constant)[None, :, None]
    return Z - Z.mean(axis=2, keepdims=True)


def pca_variance(D):
    """Cumulative fraction of variance explained by PCs of the unit dimension, with
    samples = (time, condition) pairs (D already centred). Returns [min(N, T*C)]."""
    X = D.transpose(0, 2, 1).reshape(-1, D.shape[1])
    s = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2
    return np.cumsum(s) / s.sum()


def top_pcs(D, k=K_JPCA):
    """X [C, T, k]: D projected onto its top k PCs (unit dimension)."""
    T, N, C = D.shape
    flat = D.transpose(0, 2, 1).reshape(-1, N)
    flat = flat - flat.mean(0)
    _, _, Vt = np.linalg.svd(flat, full_matrices=False)
    return (flat @ Vt[:k].T).reshape(T, C, k).transpose(1, 0, 2)


def _skew_basis(k):
    basis = []
    for i in range(k):
        for j in range(i + 1, k):
            B = np.zeros((k, k))
            B[i, j], B[j, i] = 1.0, -1.0
            basis.append(B)
    return basis


def jpca(X, bin_s):
    """X [C, T, k] -> dict: r2_full (unconstrained M), r2_skew, rotational_share
    (r2_skew / r2_full), frequency_hz of the top jPC plane, plane [k, 2] (orthonormal),
    M, M_skew."""
    x = X[:, :-1].reshape(-1, X.shape[2])
    dx = (X[:, 1:] - X[:, :-1]).reshape(-1, X.shape[2])
    ss_tot = ((dx - dx.mean(0)) ** 2).sum()
    M = np.linalg.lstsq(x, dx, rcond=None)[0].T                 # dx ≈ x M^T
    r2_full = 1 - ((dx - x @ M.T) ** 2).sum() / ss_tot
    basis = _skew_basis(X.shape[2])
    design = np.stack([(x @ B.T).ravel() for B in basis], axis=1)
    coef = np.linalg.lstsq(design, dx.ravel(), rcond=None)[0]
    M_skew = sum(c * B for c, B in zip(coef, basis))
    r2_skew = 1 - ((dx - x @ M_skew.T) ** 2).sum() / ss_tot
    values, vectors = np.linalg.eig(M_skew)
    top = int(np.argmax(np.abs(values.imag)))
    plane, _ = np.linalg.qr(np.stack([vectors[:, top].real, vectors[:, top].imag], axis=1))
    return {"r2_full": float(r2_full), "r2_skew": float(r2_skew),
            "rotational_share": float(r2_skew / r2_full) if r2_full > 0 else float("nan"),
            "frequency_hz": float(abs(values[top].imag) / (2 * np.pi * bin_s)),
            "plane": plane, "M": M, "M_skew": M_skew}


def mode_moments(D):
    """Second moments along each mode of D [T, N, C]: (Σ_T [T,T], Σ_N [N,N], Σ_C [C,C])."""
    T, N, C = D.shape
    return (np.einsum("tnc,snc->ts", D, D), np.einsum("tnc,tmc->nm", D, D), np.einsum("tnc,tnd->cd", D, D))


def tme_fit(D):
    """Fit the TME distribution to D [T, N, C]. Returns (Q_T, Q_N, Q_C, scale [T, N, C]):
    a surrogate is (Q_T, Q_N, Q_C) applied to standard normal noise times scale."""
    eig = []
    for Sigma in mode_moments(D):
        values, vectors = np.linalg.eigh(Sigma)
        kept = values > ZERO_TOL * values.max()
        eig.append((values[kept], vectors[:, kept]))
    (sT, QT), (sN, QN), (sC, QC) = eig
    sizes = [len(sT), len(sN), len(sC)]
    targets = [sT, sN, sC]

    def unpack(log_l):
        a, b = sizes[0], sizes[0] + sizes[1]
        return np.exp(log_l[:a]), np.exp(log_l[a:b]), np.exp(log_l[b:])

    def dual(log_l):
        lT, lN, lC = unpack(log_l)
        s = lT[:, None, None] + lN[None, :, None] + lC[None, None, :]
        value = sum(float(t @ l) for t, l in zip(targets, (lT, lN, lC))) - np.log(s).sum()
        inv = 1.0 / s
        grads = [targets[0] - inv.sum((1, 2)), targets[1] - inv.sum((0, 2)), targets[2] - inv.sum((0, 1))]
        return value, np.concatenate([g * l for g, l in zip(grads, (lT, lN, lC))])     # chain rule for log

    # Start: each mode's multiplier spreads its eigenvalue evenly (a rough scale guess).
    total = sT.sum()
    start = np.concatenate([np.log(np.full(n, np.prod(sizes) / (3 * total))) for n in sizes])
    fit = minimize(dual, start, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-10})
    lT, lN, lC = unpack(fit.x)
    scale = 1.0 / np.sqrt(lT[:, None, None] + lN[None, :, None] + lC[None, None, :])
    return QT, QN, QC, scale


def tme_sample(model, rng):
    """One TME surrogate tensor [T, N, C] from tme_fit's output."""
    QT, QN, QC, scale = model
    z = rng.standard_normal(scale.shape) * scale
    return np.einsum("ti,nj,ck,ijk->tnc", QT, QN, QC, z)
