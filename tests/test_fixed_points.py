"""Known-answer gate for the Experiment F2 fixed-point finder (experiments/fixed_points.py),
required by the frozen spec before any day-0 use:
  - the written-out GRU step equals torch's nn.GRU step;
  - a 2-unit linear map with a planted fixed point and known eigenvalues: recovered exactly
    (point within 1e-6, eigenvalues within 1e-4), one point after merging;
  - a small GRU trained on a 3-bit flip-flop: its 8 memory attractors (found by running the
    network at zero input until it stops moving) are each recovered by the finder from
    trajectory states, as stable fixed points, with Jacobian eigenvalues within 1e-4 of those
    at the simulated attractor.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import fixed_points as fp


def test_gru_step_matches_torch():
    torch.manual_seed(0)
    gru = nn.GRU(5, 7, batch_first=True).double()
    x = torch.randn(5, dtype=torch.float64)
    h = torch.randn(3, 7, dtype=torch.float64)
    expected = gru(x.expand(3, 1, 5), h[None])[1][0]
    got = fp.gru_step_fn(gru, x.numpy())(h)
    assert torch.allclose(got, expected, atol=1e-12)


def test_linear_map_known_answer():
    theta, radius = 0.3, 0.9
    A = radius * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    b = np.array([0.4, -0.2])
    At, bt = torch.tensor(A), torch.tensor(b)
    step = lambda h: h @ At.T + bt
    planted = np.linalg.solve(np.eye(2) - A, b)
    inits = np.random.default_rng(0).normal(0, 2, size=(50, 2))
    points = fp.find(step, inits, scale=2.0)
    assert len(points) == 1 and points[0]["kind"] == "fixed"
    assert np.abs(points[0]["h"] - planted).max() < 1e-6
    assert np.allclose(np.sort_complex(points[0]["eigenvalues"]), np.sort_complex(np.linalg.eigvals(A)), atol=1e-4)
    d = fp.describe(points[0])
    assert d["stable"] and d["n_slow_modes"] == 0                       # |λ| = 0.9 < 0.95


def flip_flop_batch(rng, batch, steps, p=0.05):
    u = np.zeros((batch, steps, 3))
    u[:, 0] = rng.choice([-1.0, 1.0], size=(batch, 3))                 # every bit set at t = 0
    pulses = rng.random((batch, steps, 3)) < p
    u[pulses] = rng.choice([-1.0, 1.0], size=pulses.sum())
    y = np.zeros_like(u)
    state = u[:, 0].copy()
    for t in range(steps):
        state = np.where(u[:, t] != 0, u[:, t], state)
        y[:, t] = state
    return torch.tensor(u, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def test_flip_flop_gru_known_answer():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    gru, out = nn.GRU(3, 24, batch_first=True), nn.Linear(24, 3)
    opt = torch.optim.Adam(list(gru.parameters()) + list(out.parameters()), lr=1e-2)
    for _ in range(600):
        u, y = flip_flop_batch(rng, 64, 60)
        loss = ((out(gru(u)[0]) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    u, y = flip_flop_batch(rng, 64, 200)
    with torch.no_grad():
        z, _ = gru(u)
        accuracy = (torch.sign(out(z)) == y).float().mean().item()
    assert accuracy > 0.98, f"flip-flop GRU did not learn the task (accuracy {accuracy:.3f}); the gate needs a trained net"

    step = fp.gru_step_fn(gru, np.zeros(3))
    attractors = []
    with torch.no_grad():
        for bits in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
            u0 = torch.zeros(1, 30, 3)
            u0[0, 0] = torch.tensor(bits, dtype=torch.float32)
            h = gru(u0)[1][0].double()
            for _ in range(5000):
                h = step(h)
            assert 0.5 * ((step(h) - h) ** 2).sum().item() < 1e-14
            attractors.append(h[0].numpy())
    attractors = np.array(attractors)

    states = z.reshape(-1, 24).double().numpy()
    inits = states[np.random.default_rng(1).choice(len(states), 400, replace=False)]
    scale = float(np.sqrt(((states - states.mean(0)) ** 2).sum(1).mean()))
    points = fp.find(step, inits, scale)
    fixed = [p for p in points if p["kind"] == "fixed"]
    for a in attractors:
        nearest = min(fixed, key=lambda p: np.linalg.norm(p["h"] - a))
        assert np.linalg.norm(nearest["h"] - a) < 1e-4
        assert fp.describe(nearest)["stable"]
        expected = np.sort_complex(fp.jacobian_eigs(step, a)[0])
        assert np.allclose(np.sort_complex(nearest["eigenvalues"]), expected, atol=1e-4)


# ---------------------------------------------------------------- v2 gate (spec experiment-f-interpretability-v2)
W, K = 2.0, 5.0
H_STAR = 0.9575040240772687          # root of h = tanh(2h), h > 0


def bounded_step(h):
    """GRU-like 2-unit map: candidate tanh(W h), update gate sigmoid(K (h^2 - 4)) that is ~0
    inside the box and saturates to 1 for |h| > 2 (where F(h) ~ h, the v1 artifact)."""
    n = torch.tanh(W * h)
    z = torch.sigmoid(K * (h ** 2 - 4))
    return (1 - z) * n + z * h


def analytic_eigenvalues(h):
    z = 1 / (1 + np.exp(-K * (h ** 2 - 4)))
    return np.sort((1 - z) * W * (1 - h ** 2) + z)


def test_root():
    assert abs(H_STAR - np.tanh(W * H_STAR)) < 1e-14


def test_bounded_finder_recovers_all_nine_fixed_points():
    inits = np.random.default_rng(0).uniform(-0.99, 0.99, size=(300, 2))
    accepted, rejected = fp.find_bounded(bounded_step, inits, scale=1.0)
    assert rejected == []
    fixed = [p for p in accepted if p["kind"] == "fixed"]
    assert all(np.abs(p["h"]).max() < 1 for p in accepted)
    known = [np.array([a, b]) for a in (-H_STAR, 0.0, H_STAR) for b in (-H_STAR, 0.0, H_STAR)]
    for k in known:
        match = [p for p in fixed if np.abs(p["h"] - k).max() < 1e-6]
        assert len(match) == 1, f"fixed point {k} not recovered exactly once"
        got = np.sort(match[0]["eigenvalues"].real)
        assert np.allclose(got, analytic_eigenvalues(k), atol=1e-4)
        assert np.abs(match[0]["eigenvalues"].imag).max() < 1e-12


def test_unconstrained_search_reproduces_the_v1_defect():
    inits = np.random.default_rng(1).uniform(2.5, 4.0, size=(50, 2)) * np.random.default_rng(2).choice([-1, 1], size=(50, 2))
    points = fp.find(bounded_step, inits, scale=1.0)
    assert any(np.abs(p["h"]).max() > 1 for p in points), "the unconstrained search stayed in the box"


def test_bounded_search_from_outside_stays_inside():
    inits = np.random.default_rng(1).uniform(2.5, 4.0, size=(50, 2)) * np.random.default_rng(2).choice([-1, 1], size=(50, 2))
    accepted, _ = fp.find_bounded(bounded_step, inits, scale=1.0)        # inits are clipped into the box
    assert accepted and all(np.abs(p["h"]).max() < 1 for p in accepted)


def test_acceptance_distance_rule():
    trajectory = np.array([[H_STAR, H_STAR], [H_STAR, 0.9]])
    scale = 1.0
    inits = np.array([[0.9, 0.9], [-0.9, -0.9]])  # converge to (h*, h*) (distance 0) and (-h*, -h*) (far)
    accepted, rejected = fp.find_bounded(bounded_step, inits, scale, trajectory=trajectory, max_distance=0.25)
    assert len(accepted) == 1 and np.abs(accepted[0]["h"] - H_STAR).max() < 1e-6 and accepted[0]["distance"] < 1e-6
    assert len(rejected) == 1 and rejected[0]["distance"] > 0.25
    assert np.isclose(fp.nearest_distance(np.array([[0.0, 0.0]]), trajectory)[0], np.hypot(H_STAR, 0.9))


def test_acceptance_distance_is_a_held_out_percentile():
    trajectory = np.zeros((1, 2))
    held_out = np.column_stack([np.arange(1, 101) / 100, np.zeros(100)])     # distances 0.01 .. 1.00
    assert np.isclose(fp.acceptance_distance(trajectory, held_out, 95), np.percentile(np.arange(1, 101) / 100, 95))
