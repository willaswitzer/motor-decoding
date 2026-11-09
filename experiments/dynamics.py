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


def tme_fit(D, max_iter=500, tol=1e-9):
    """Fit the TME distribution to D [T, N, C]. Returns (Q_T, Q_N, Q_C, scale [t, n, c]):
    a surrogate is (Q_T, Q_N, Q_C) applied to standard normal noise times scale, on each
    mode's nonzero-eigenvalue subspace.

    The multipliers solve the convex dual F(L) = Σ_k σ_k·L_k - Σ log(L_T ⊕ L_N ⊕ L_C) by
    damped Newton steps directly in L: individual multipliers may be negative, only every
    sum L_T[t] + L_N[n] + L_C[c] must stay positive (backtracking keeps it so). The Hessian
    is singular along the Kronecker sum's degeneracy (a constant moved between modes changes
    no sum), so the step uses a pseudo-inverse. (A first version optimized log L, which
    forced every multiplier positive and could not reach the optimum; 2026-11-09.)
    Stops when every mode's relative moment mismatch (Frobenius, = the eigenvalue mismatch
    in that mode's eigenbasis) is below tol; if max_iter is reached first, the model is
    returned as is and callers check it with tme_moment_errors (Experiment B's gate)."""
    energy = float((D ** 2).sum())
    D = D / np.sqrt(energy)                       # solve at unit total energy
    eig = []
    for Sigma in mode_moments(D):
        values, vectors = np.linalg.eigh(Sigma)
        kept = values > ZERO_TOL * values.max()
        eig.append((values[kept], vectors[:, kept]))
    (sT, QT), (sN, QN), (sC, QC) = eig
    nT, nN, nC = len(sT), len(sN), len(sC)
    sigma = np.concatenate([sT, sN, sC])
    n_cells = nT * nN * nC
    L = np.concatenate([np.full(nT, n_cells / 3.0), np.full(nN, n_cells / 3.0), np.full(nC, n_cells / 3.0)])

    def split(v):
        return v[:nT], v[nT:nT + nN], v[nT + nN:]

    def sums(v):
        a, b, c = split(v)
        return a[:, None, None] + b[None, :, None] + c[None, None, :]

    def objective(v):
        s = sums(v)
        return np.inf if np.any(s <= 0) else float(sigma @ v - np.log(s).sum())

    for _ in range(max_iter):
        s = sums(L)
        inv, inv2 = 1.0 / s, 1.0 / s ** 2
        grad = sigma - np.concatenate([inv.sum((1, 2)), inv.sum((0, 2)), inv.sum((0, 1))])
        gT, gN, gC = split(grad)
        if max(np.linalg.norm(g) / np.linalg.norm(t) for g, t in zip((gT, gN, gC), (sT, sN, sC))) < tol:
            break
        H = np.zeros((len(L), len(L)))
        iT, iN, iC = slice(0, nT), slice(nT, nT + nN), slice(nT + nN, None)
        H[iT, iT] = np.diag(inv2.sum((1, 2)))
        H[iN, iN] = np.diag(inv2.sum((0, 2)))
        H[iC, iC] = np.diag(inv2.sum((0, 1)))
        H[iT, iN] = inv2.sum(2)
        H[iT, iC] = inv2.sum(1)
        H[iN, iC] = inv2.sum(0)
        H[iN, iT], H[iC, iT], H[iC, iN] = H[iT, iN].T, H[iT, iC].T, H[iN, iC].T
        step = -np.linalg.pinv(H, rcond=1e-12) @ grad
        f0, t = objective(L), 1.0
        while objective(L + t * step) > f0 + 1e-4 * t * (grad @ step) and t > 1e-12:
            t *= 0.5
        L = L + t * step
    lT, lN, lC = split(L)
    scale = np.sqrt(energy) / np.sqrt(lT[:, None, None] + lN[None, :, None] + lC[None, None, :])
    return QT, QN, QC, scale


def tme_expected_moments(model):
    """Exact expected mode second moments of the TME surrogates (no sampling):
    E[Σ_T] = Q_T diag(Σ_{n,c} scale²) Q_T^T, and likewise for N and C."""
    QT, QN, QC, scale = model
    v = scale ** 2
    return (QT @ np.diag(v.sum((1, 2))) @ QT.T, QN @ np.diag(v.sum((0, 2))) @ QN.T, QC @ np.diag(v.sum((0, 1))) @ QC.T)


def tme_moment_errors(D, model):
    """Relative Frobenius error of the expected surrogate mode moments vs the data's."""
    return [float(np.linalg.norm(e - t) / np.linalg.norm(t)) for e, t in zip(tme_expected_moments(model), mode_moments(D))]


def tme_sample(model, rng):
    """One TME surrogate tensor [T, N, C] from tme_fit's output."""
    QT, QN, QC, scale = model
    z = rng.standard_normal(scale.shape) * scale
    return np.einsum("ti,nj,ck,ijk->tnc", QT, QN, QC, z)
