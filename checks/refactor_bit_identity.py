"""Re-proof (2026-11-08) that the two decoders/ refactors left deep-decoder training bit-identical.

Refactors and the commits that bracket them:
  - silence_units extracted from GRUDecoder.fit: cb8f2ea (parent, pre-refactor) -> bcf3492.
  - chunk_starts and chunk_loss extracted:      c02dbe5 (parent; decoders/ identical to
    bcf3492) -> 9b07da5.
cb8f2ea's decoders/ is identical to 581bf36's (the code the cached bin-center models were
trained with; checks/retrain_proof.py), so cb8f2ea -> bcf3492 -> 9b07da5 links that code to
the code after both refactors.

How: for each commit, a temporary git worktree; in a fresh plain Python process (not
pytest), with torch threads set to THREADS, the same short same-seed fits are trained on
SYNTHETIC Poisson spikes (3000 bins x 20 units; no data.py, so the label regime plays no
part): GRU with unit dropout 0.5, GRU without dropout, Transformer with unit dropout 0.5
(3 epochs, seed 0). Every state_dict tensor is then compared between the commits of each
pair: count = tensors exactly equal (torch.equal) / tensors in the trained network's
state_dict; the JSON also lists each tensor's max absolute difference.

Usage:  python checks/refactor_bit_identity.py              # writes checks/refactor_bit_identity.json
        (internal) python checks/refactor_bit_identity.py fit <code dir> <out.pt>
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_JSON = REPO / "checks" / "refactor_bit_identity.json"
THREADS = 4
SEED = 0
N_BINS = 3000
N_UNITS = 20
EPOCHS = 3
COMMITS = {"pre_refactor": "cb8f2ea", "after_silence_units": "bcf3492",
           "before_chunk_refactor": "c02dbe5", "after_chunk_refactor": "9b07da5"}
PAIRS = [("silence_units refactor", "pre_refactor", "after_silence_units"),
         ("chunk_starts/chunk_loss refactor", "before_chunk_refactor", "after_chunk_refactor"),
         ("both refactors", "pre_refactor", "after_chunk_refactor")]


def fit(code_dir, out_path):
    """Train the three configurations with the decoders/ in code_dir; save their weights."""
    import numpy as np
    import torch

    sys.path.insert(0, str(code_dir))
    torch.set_num_threads(THREADS)
    from decoders.rnn import GRUDecoder
    from decoders.transformer import TransformerDecoder
    import decoders.rnn as rnn_module
    assert Path(rnn_module.__file__).resolve().is_relative_to(Path(code_dir).resolve())

    rng = np.random.default_rng(SEED)
    spikes = rng.poisson(0.5, size=(N_BINS, N_UNITS)).astype(np.float32)
    velocity = np.stack([spikes[:, :10].sum(1), spikes[:, 10:].sum(1)], axis=1)
    train = np.zeros(N_BINS, bool)
    train[:2000] = True
    val = np.zeros(N_BINS, bool)
    val[2000:2500] = True
    configs = {
        "gru_dropout": GRUDecoder(hidden=16, max_epochs=EPOCHS, unit_dropout=0.5, seed=SEED),
        "gru_plain": GRUDecoder(hidden=16, max_epochs=EPOCHS, unit_dropout=0.0, seed=SEED),
        "transformer_dropout": TransformerDecoder(d_model=16, n_layers=1, n_heads=2, max_epochs=EPOCHS,
                                                  unit_dropout=0.5, seed=SEED),
    }
    weights = {}
    for name, decoder in configs.items():
        decoder.fit(spikes, velocity, train, val)
        weights[name] = decoder.net.state_dict()
    torch.save({"weights": weights, "torch": torch.__version__, "threads": torch.get_num_threads(),
                "device": "cpu"}, out_path)


def main():
    import torch

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        saved = {}
        runtime = {}
        for role, commit in COMMITS.items():
            worktree = scratch / f"wt_{commit}"
            subprocess.run(["git", "worktree", "add", "-q", "--detach", str(worktree), commit], cwd=REPO, check=True)
            try:
                out_path = scratch / f"{commit}.pt"
                subprocess.run([sys.executable, __file__, "fit", str(worktree), str(out_path)], check=True)
                loaded = torch.load(out_path, weights_only=False)
                saved[role] = loaded["weights"]
                runtime[commit] = {"torch": loaded["torch"], "threads": loaded["threads"], "device": loaded["device"]}
            finally:
                subprocess.run(["git", "worktree", "remove", "--force", str(worktree)], cwd=REPO, check=True)

    result = {"commits": COMMITS, "runtime": runtime, "seed": SEED, "data": "synthetic Poisson, no data.py",
              "process": "fresh plain Python process per commit (not pytest)",
              "count_meaning": "tensors exactly equal (torch.equal) / tensors in the trained network's state_dict",
              "pairs": {}}
    all_reproduced = True
    for pair_name, first, second in PAIRS:
        pair = {"from": COMMITS[first], "to": COMMITS[second], "configs": {}}
        for config in saved[first]:
            tensors = {}
            n_equal = 0
            for key, value in saved[first][config].items():
                other = saved[second][config][key]
                equal = bool(torch.equal(value, other))
                if equal:
                    n_equal += 1
                tensors[key] = {"equal": equal, "max_abs_diff": float((value.float() - other.float()).abs().max())}
            total = len(saved[first][config])
            pair["configs"][config] = {"count": f"{n_equal}/{total}", "tensors": tensors}
            if n_equal != total:
                all_reproduced = False
            print(f"{pair_name} ({COMMITS[first]} -> {COMMITS[second]}), {config}: {n_equal}/{total} tensors bit-identical")
        result["pairs"][pair_name] = pair
    result["all_bit_identical"] = all_reproduced
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"runtime: {runtime}")
    print(f"all bit-identical: {all_reproduced}; saved {OUT_JSON}")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "fit":
        fit(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()
