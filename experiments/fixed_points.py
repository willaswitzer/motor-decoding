"""Fixed and slow points of a discrete-time map (Experiment F2; spec
docs/specs/experiment-f-interpretability-v1.md; method after Sussillo & Barak 2013, library
L15, with the discrete-map adaptation and thresholds that are our own choices).

For a map h -> F(h) (one GRU step at a fixed input), minimize q(h) = ½‖F(h) − h‖² from many
initial states with L-BFGS in float64; classify by q (fixed < FIXED_Q, slow < SLOW_Q); merge
near-duplicates; linearize each point (Jacobian eigenvalues).
"""
import numpy as np
import torch

FIXED_Q = 1e-8
SLOW_Q = 1e-4
MAX_ITER = 2000
MERGE_RELATIVE = 1e-3
SLOW_MODE = 0.95
BIN_S = 0.02


def gru_step_fn(gru, x):
    """One step of a single-layer torch nn.GRU at a constant input x [n_in], in float64:
    returns step(h [B, H]) -> [B, H]. Written out from nn.GRU's equations (gate order r, z, n)."""
    W_ih = gru.weight_ih_l0.detach().double()
    W_hh = gru.weight_hh_l0.detach().double()
    b_ih = gru.bias_ih_l0.detach().double()
    b_hh = gru.bias_hh_l0.detach().double()
    gi = (W_ih @ torch.as_tensor(x, dtype=torch.float64)) + b_ih          # input term is constant
    H = W_hh.shape[1]

    def step(h):
        gh = h @ W_hh.T + b_hh
        r = torch.sigmoid(gi[:H] + gh[:, :H])
        z = torch.sigmoid(gi[H:2 * H] + gh[:, H:2 * H])
        n = torch.tanh(gi[2 * H:] + r * gh[:, 2 * H:])
        return (1 - z) * n + z * h
    return step


def minimize_q(step, inits, max_iter=MAX_ITER, batch=100):
    """L-BFGS on q from each initial state (rows of inits [K, H]); returns (points [K, H], q [K])."""
    points, qs = [], []
    for s in range(0, len(inits), batch):
        h = torch.tensor(inits[s:s + batch], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([h], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.25),
                                tolerance_grad=1e-16, tolerance_change=1e-24, history_size=50,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = 0.5 * ((step(h) - h) ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            q = 0.5 * ((step(h) - h) ** 2).sum(1)
        points.append(h.detach().numpy())
        qs.append(q.numpy())
    return np.concatenate(points), np.concatenate(qs)


def merge(points, qs, scale, relative=MERGE_RELATIVE):
    """Keep the lowest-q representative of every group closer than relative × scale."""
    keep = []
    for i in np.argsort(qs):
        if all(np.linalg.norm(points[i] - points[j]) >= relative * scale for j in keep):
            keep.append(i)
    return np.array(keep, int)


def jacobian_eigs(step, h):
    """Eigenvalues and eigenvectors of ∂F/∂h at h [H] (float64)."""
    J = torch.autograd.functional.jacobian(lambda v: step(v[None])[0], torch.tensor(h, dtype=torch.float64))
    vals, vecs = np.linalg.eig(J.numpy())
    return vals, vecs


def find(step, inits, scale):
    """Fixed and slow points from inits [K, H]. Returns a list of dicts (one per merged point):
    h, q, kind ('fixed' or 'slow'), eigenvalues, eigenvectors."""
    points, qs = minimize_q(step, inits)
    ok = qs < SLOW_Q
    points, qs = points[ok], qs[ok]
    out = []
    for i in merge(points, qs, scale):
        vals, vecs = jacobian_eigs(step, points[i])
        out.append({"h": points[i], "q": float(qs[i]), "kind": "fixed" if qs[i] < FIXED_Q else "slow",
                    "eigenvalues": vals, "eigenvectors": vecs})
    return out


def describe(point, bin_s=BIN_S, slow=SLOW_MODE):
    """Summary numbers of one point's linearization."""
    lam = point["eigenvalues"]
    mags = np.abs(lam)
    slow_modes = mags > slow
    angles = np.angle(lam[slow_modes])
    freqs = sorted({round(float(abs(a)) / (2 * np.pi * bin_s), 3) for a in angles if abs(a) > 1e-9})
    return {"kind": point["kind"], "q": point["q"], "stable": bool(mags.max() < 1), "max_abs_eig": float(mags.max()),
            "n_slow_modes": int(slow_modes.sum()), "n_unstable": int((mags >= 1).sum()),
            "slow_rotation_hz": freqs}


def slow_subspace(point, slow=SLOW_MODE):
    """Orthonormal real basis [H, k] of the slow eigenvectors (real and imaginary parts)."""
    vecs = point["eigenvectors"][:, np.abs(point["eigenvalues"]) > slow]
    if vecs.shape[1] == 0:
        return np.zeros((len(point["h"]), 0))
    real = np.concatenate([vecs.real, vecs.imag], axis=1)
    u, s, _ = np.linalg.svd(real, full_matrices=False)
    return u[:, s > 1e-8 * s.max()]


# ---------------------------------------------------------------- v2 (spec experiment-f-interpretability-v2)
# A GRU state cannot leave [-1, 1]^H, so the v2 search is constrained to the open box via
# h = tanh(z), and points are accepted only within a fixed distance of the trajectories.

ACCEPT_PERCENTILE = 95       # D = 95th percentile of validation states' nearest-training-state distance (v2 spec)
OLD_RELATIVE = 0.25          # the first v2 draft's D = 0.25 x trajectory scale, reported alongside (descriptive)
BOX_CLIP = 1 - 1e-6


def minimize_q_bounded(step, inits, max_iter=MAX_ITER, batch=100):
    """L-BFGS on q(tanh z) from z0 = atanh(clip(inits)); returns (points in (-1, 1)^H, q)."""
    points, qs = [], []
    z_all = np.arctanh(np.clip(inits, -BOX_CLIP, BOX_CLIP))
    for s in range(0, len(z_all), batch):
        z = torch.tensor(z_all[s:s + batch], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([z], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.25),
                                tolerance_grad=1e-16, tolerance_change=1e-24, history_size=50,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            h = torch.tanh(z)
            loss = 0.5 * ((step(h) - h) ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            h = torch.tanh(z)
            q = 0.5 * ((step(h) - h) ** 2).sum(1)
        points.append(h.numpy())
        qs.append(q.numpy())
    return np.concatenate(points), np.concatenate(qs)


def nearest_distance(points, reference, chunk=1000):
    """Euclidean distance from each point [K, H] to its nearest reference state [M, H]."""
    ref = np.asarray(reference, dtype=np.float64)
    ref_sq = (ref ** 2).sum(1)
    out = []
    for s in range(0, len(points), chunk):
        p = np.asarray(points[s:s + chunk], dtype=np.float64)
        d2 = (p ** 2).sum(1)[:, None] + ref_sq[None] - 2 * p @ ref.T
        out.append(np.sqrt(np.maximum(d2.min(1), 0)))
    return np.concatenate(out) if out else np.zeros(0)


def acceptance_distance(trajectory, held_out, percentile=ACCEPT_PERCENTILE):
    """D: the given percentile of held-out states' distances to their nearest trajectory state."""
    return float(np.percentile(nearest_distance(held_out, trajectory), percentile))


def find_bounded(step, inits, scale, trajectory=None, max_distance=None):
    """v2 search. Returns (accepted, rejected): accepted is a list of point dicts as find()
    returns, each with "distance" to the nearest trajectory state; rejected lists the merged
    points farther than max_distance (dicts with h, q, kind, distance; not linearized).
    trajectory=None or max_distance=None accepts every point (used by the known-answer gate)."""
    points, qs = minimize_q_bounded(step, inits)
    ok = qs < SLOW_Q
    points, qs = points[ok], qs[ok]
    keep = merge(points, qs, scale)
    dist = nearest_distance(points[keep], trajectory) if trajectory is not None else np.zeros(len(keep))
    limit = np.inf if (trajectory is None or max_distance is None) else max_distance
    accepted, rejected = [], []
    for i, dd in zip(keep, dist):
        item = {"h": points[i], "q": float(qs[i]), "kind": "fixed" if qs[i] < FIXED_Q else "slow", "distance": float(dd)}
        if dd <= limit:
            item["eigenvalues"], item["eigenvectors"] = jacobian_eigs(step, points[i])
            accepted.append(item)
        else:
            rejected.append(item)
    return accepted, rejected
