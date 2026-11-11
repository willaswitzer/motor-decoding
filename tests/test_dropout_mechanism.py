"""Known-answer tests for the dropout-mechanism measurement (experiments/dropout_mechanism.py; spec
docs/specs/dropout-mechanism-v1.md), plus mutants the tests must catch."""
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import dropout_mechanism as M

rng = np.random.default_rng(0)
A = torch.tensor(np.diag([0.5, 0.3, 0.6]), dtype=torch.float32)
B = torch.tensor(rng.normal(size=(3, 4)), dtype=torch.float32)       # 4 input units of different weight
C = torch.tensor(rng.normal(size=(2, 3)), dtype=torch.float32)


def linear_run(x, offs, h0):
    """h' = A h + B x, y = C h, for inputs x + offs (the seq_run signature)."""
    h, out = h0.clone(), []
    for t in range(x.shape[0]):
        h = h @ A.T + (x[t][None] + offs[:, 0]) @ B.T
        out.append(h @ C.T)
    return torch.stack(out, 1)


def test_offset_sensitivity_equals_the_steady_state_gain():
    L = 200
    x = torch.tensor(rng.normal(size=(L, 4)), dtype=torch.float32)
    dnorm, _ = M.offset_sensitivity(linear_run, x, torch.zeros(3), 0.01, torch.ones(2))
    gain = (C @ torch.linalg.inv(torch.eye(3) - A) @ B).numpy()                # [2, 4]
    want = np.linalg.norm(gain, axis=0)
    assert np.allclose(dnorm[:, 50:].mean(1), want, rtol=1e-3)               # after the transient
    # Mutant: offsetting every unit at once would give one value for all units; ours differ by unit.
    assert np.std(want) > 0.05 and np.allclose(dnorm[:, -1], want, rtol=1e-3)


def alternating_run(x, offs, h0):
    """A toy sequence model whose output is the input offset with a sign that alternates by bin:
    y[b, t] = (-1)^t * offs[b, 0, :2], so dy/dx_u = (-1)^t e_u (norm 1 at every bin, signed mean 0)."""
    L = x.shape[0]
    sign = torch.tensor([(-1.0) ** t for t in range(L)])
    return offs[:, :, :2].repeat(1, L, 1) * sign[None, :, None]


def sensitivity_per_unit(offset_fn):
    x = torch.zeros(4, 2)
    dnorm, _ = offset_fn(alternating_run, x, torch.zeros(1), 0.01, torch.ones(2))
    sums, counts = M.per_trial_sums(dnorm, np.array([0, 0, 1, 1]))
    return sums.sum(1) / counts.sum()


def test_norm_per_bin_before_averaging():
    assert np.allclose(sensitivity_per_unit(M.offset_sensitivity), [1.0, 1.0])


def test_norm_per_bin_check_catches_signed_mutants():
    """Each mutant is M.offset_sensitivity's own source with one line changed, so the check above
    must fail on the code, not on a literal (audit 2026-11-11, M3's pattern)."""
    import inspect
    source = inspect.getsource(M.offset_sensitivity)
    keep = "    return d.norm(dim=-1).numpy(), y[-1].numpy()"
    assert source.count(keep) == 1
    for mutant_line in ["    return d.sum(dim=-1).numpy(), y[-1].numpy()",            # signed, summed over outputs
                        "    return d[..., 0].numpy(), y[-1].numpy()"]:               # signed first output
        namespace = {"torch": torch}
        exec(source.replace(keep, mutant_line), namespace)
        assert not np.allclose(sensitivity_per_unit(namespace["offset_sensitivity"]), [1.0, 1.0])


def test_participation_ratio_and_top_share():
    assert M.participation_ratio(np.eye(100)[3]) == 1.0
    assert abs(M.participation_ratio(np.ones(100)) - 100.0) < 1e-9
    s = np.array([3.0, 1.0, 1.0, 1.0])
    assert abs(M.participation_ratio(s) - 36.0 / 12.0) < 1e-12
    # Mutant: PR on s² would give (12)² / (81 + 3) = 1.714..., not 3.
    assert abs((s ** 2).sum() ** 2 / (s ** 4).sum() - M.participation_ratio(s)) > 0.5
    v = np.arange(1, 21, dtype=float)
    assert abs(M.top_share(v, 10) - v[10:].sum() / v.sum()) < 1e-12
    # Batched form.
    assert np.allclose(M.participation_ratio(np.stack([np.ones(5), np.eye(5)[0]])), [5.0, 1.0])


def test_per_trial_sums_skip_unscored_bins():
    dnorm = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    sums, counts = M.per_trial_sums(dnorm, np.array([-1, 0, 0, 1, -1]))
    assert sums.tolist() == [[5.0, 4.0]] and counts.tolist() == [2.0, 1.0]
