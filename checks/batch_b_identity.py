"""Proof that readability batch B (plain control flow; audit 2026-11-11 plan, steps 2-3) changes no behavior.

Batch B rewrote conditional expressions and comprehensions as plain if/else and loops in
decoders/rnn.py, decoders/transformer.py, experiments/channel_loss_random.py (run) and
experiments/channel_loss_structured.py. This check compares the BEFORE code (a git worktree of the
given commit) with this checkout's code (AFTER):

  1. AST, per function: every function and method of the four files, and each module's skeleton
     (everything outside function bodies), must have an identical AST before and after, except the
     functions batch B edited (EDITED). For those, the old and new source are written to the JSON
     for review; their equivalence is shown by parts 2 and the cache re-score (step 5, a separate run).
  2. Same-seed refits, one fresh plain Python process per side (not pytest), torch threads = THREADS:
     - synthetic Poisson spikes (3000 bins x 20 units, as checks/refactor_bit_identity.py):
       GRU plain, GRU unit dropout 0.5, GRU with 2 layers (exercises the between-layer dropout
       branch), GRU on a 20-bin training set with chunk 20 (2 chunks per epoch from 1 start, so the
       with-replacement sampling branch runs), Transformer plain and with unit dropout 0.5, and
       corruption_training.AugmentedGRUDecoder (it reuses decoders/rnn.py's helpers);
     - real data, seed 1, 3 epochs: GRU and Transformer on monkey M day 0, the Experiment A split.
     Compared: every state_dict tensor (torch.equal), x_mu, x_sd, y_mu, y_sd, the validation
     history, the epochs run, and predict() with rows=None, a boolean mask and an int index array.

Usage (from the AFTER checkout):  python checks/batch_b_identity.py <BEFORE commit>
        writes checks/batch_b_identity.json; exit 1 unless everything is identical.
        (internal) python checks/batch_b_identity.py fit <code dir> <out.pt>
"""
import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_JSON = REPO / "checks" / "batch_b_identity.json"
THREADS = 4
FILES = ["decoders/rnn.py", "decoders/transformer.py", "experiments/channel_loss_random.py",
         "experiments/channel_loss_structured.py"]
EDITED = {
    "decoders/rnn.py": {"_Net.__init__", "GRUDecoder.fit", "GRUDecoder.predict", "GRUDecoder.step_latency_us"},
    "decoders/transformer.py": {"TransformerDecoder.predict"},
    "experiments/channel_loss_random.py": {"run"},
    "experiments/channel_loss_structured.py": {"conditions", "run", "_pairs", "_summarize", "plot_figure"},
}


# ----------------------------------------------------------------------------- part 1: AST

def function_dumps(source):
    """{qualified name: ast.dump} for every function and method, plus "<module skeleton>": the module
    with every function body replaced by `pass`."""
    tree = ast.parse(source)
    out = {}

    def visit(node, prefix):
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[prefix + child.name] = ast.dump(child, include_attributes=False)
            elif isinstance(child, ast.ClassDef):
                visit(child, prefix + child.name + ".")
    visit(tree, "")
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.body = [ast.Pass()]
    out["<module skeleton>"] = ast.dump(tree, include_attributes=False)
    return out


def function_sources(source):
    tree = ast.parse(source)
    out = {}

    def visit(node, prefix):
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[prefix + child.name] = ast.get_source_segment(source, child)
            elif isinstance(child, ast.ClassDef):
                visit(child, prefix + child.name + ".")
    visit(tree, "")
    return out


def compare_ast(before_root):
    result, ok = {}, True
    for rel in FILES:
        before = (before_root / rel).read_text()
        after = (REPO / rel).read_text()
        b, a = function_dumps(before), function_dumps(after)
        differing = sorted(name for name in set(b) | set(a) if b.get(name) != a.get(name))
        unexpected = sorted(set(differing) - EDITED[rel])
        unchanged_edited = sorted(EDITED[rel] - set(differing))
        sb, sa = function_sources(before), function_sources(after)
        result[rel] = {"n_compared": len(set(b) | set(a)), "differing": differing,
                       "unexpected_differences": unexpected, "listed_as_edited_but_identical": unchanged_edited,
                       "edited_source": {name: {"before": sb.get(name), "after": sa.get(name)} for name in differing}}
        if unexpected:
            ok = False
        print(f"AST {rel}: {len(set(b) | set(a))} units compared; differing {differing}; unexpected {unexpected}")
    return result, ok


# ----------------------------------------------------------------------------- part 2: refits

def fit(code_dir, out_path):
    """Train every configuration with the code in code_dir; save weights, statistics and predictions."""
    import numpy as np
    import torch

    sys.path[:0] = [str(code_dir / "experiments"), str(code_dir)]
    torch.set_num_threads(THREADS)
    import decoders.rnn as rnn_module
    from decoders.rnn import GRUDecoder
    from decoders.transformer import TransformerDecoder
    from corruption_training import AugmentedGRUDecoder
    assert Path(rnn_module.__file__).resolve().is_relative_to(Path(code_dir).resolve())

    rng = np.random.default_rng(0)
    spikes = rng.poisson(0.5, size=(3000, 20)).astype(np.float32)
    velocity = np.stack([spikes[:, :10].sum(1), spikes[:, 10:].sum(1)], axis=1).astype(np.float32)
    train = np.zeros(3000, bool)
    train[:2000] = True
    val = np.zeros(3000, bool)
    val[2000:2500] = True
    tiny_train = np.zeros(3000, bool)
    tiny_train[:20] = True
    tiny_val = np.zeros(3000, bool)
    tiny_val[20:520] = True
    rows_bool = np.zeros(3000, bool)
    rows_bool[2500:2900] = True
    rows_int = np.arange(2500, 2900, 3)

    runs = {
        "gru_plain": (GRUDecoder(hidden=16, max_epochs=3, seed=0), train, val, {}),
        "gru_dropout": (GRUDecoder(hidden=16, max_epochs=3, unit_dropout=0.5, seed=0), train, val, {}),
        "gru_2_layers": (GRUDecoder(hidden=16, n_layers=2, max_epochs=3, seed=0), train, val, {}),
        "gru_with_replacement": (GRUDecoder(hidden=16, chunk=20, burn_in=10, max_epochs=3, seed=0),
                                 tiny_train, tiny_val, {}),
        "transformer_plain": (TransformerDecoder(d_model=16, n_layers=1, n_heads=2, max_epochs=3, seed=0),
                              train, val, {}),
        "transformer_dropout": (TransformerDecoder(d_model=16, n_layers=1, n_heads=2, max_epochs=3,
                                                   unit_dropout=0.5, seed=0), train, val, {}),
        "augmented_gru": (AugmentedGRUDecoder(hidden=16, max_epochs=3, seed=0), train, val,
                          {"counts": spikes.astype(np.int64)}),
    }
    saved = {}
    for name, (decoder, tr, va, extra) in runs.items():
        decoder.fit(spikes, velocity, tr, va, **extra)
        saved[name] = summary(decoder, spikes, rows_bool, rows_int)
        print(f"  {name}: fitted", flush=True)

    from common import split_trials
    from data import get_session, list_sessions
    from decoders import active_units, causal_gaussian_smooth
    session = get_session(list_sessions().path[0])
    tr, va, te = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], tr, session["bin_size"], 0.5)
    X = causal_gaussian_smooth(session["spikes"][:, keep], 2.5)
    y = session["velocity"]
    real = {"real_gru_seed1": GRUDecoder(hidden=64, max_epochs=3, seed=1),
            "real_transformer_seed1": TransformerDecoder(d_model=32, n_layers=1, n_heads=2, max_epochs=3, seed=1)}
    for name, decoder in real.items():
        decoder.fit(X, y, tr, va)
        saved[name] = summary(decoder, X, te, np.flatnonzero(te)[::2])
        print(f"  {name}: fitted", flush=True)
    torch.save({"saved": saved, "torch": torch.__version__, "threads": torch.get_num_threads()}, out_path)


def summary(decoder, X, rows_bool, rows_int):
    return {"state_dict": {k: v.clone() for k, v in decoder.net.state_dict().items()},
            "stats": [decoder.x_mu, decoder.x_sd, decoder.y_mu, decoder.y_sd],
            "history": list(decoder.history), "epochs": len(decoder.history),
            "predict": {"rows=None": decoder.predict(X), "rows=bool": decoder.predict(X, rows=rows_bool),
                        "rows=int": decoder.predict(X, rows=rows_int)}}


def compare_fits(before, after):
    import numpy as np
    import torch

    result, ok = {}, True
    for name in before:
        b, a = before[name], after[name]
        n_equal = sum(1 for k in b["state_dict"] if torch.equal(b["state_dict"][k], a["state_dict"][k]))
        n_total = len(b["state_dict"])
        stats_equal = all(np.array_equal(x, z) for x, z in zip(b["stats"], a["stats"]))
        predict_equal = {k: bool(np.array_equal(b["predict"][k], a["predict"][k])) for k in b["predict"]}
        row = {"tensors": f"{n_equal}/{n_total}", "stats_equal": stats_equal,
               "history_equal": b["history"] == a["history"], "epochs": [b["epochs"], a["epochs"]],
               "predict_equal": predict_equal}
        row["identical"] = (n_equal == n_total and stats_equal and row["history_equal"]
                            and b["epochs"] == a["epochs"] and all(predict_equal.values()))
        ok = ok and row["identical"]
        result[name] = row
        print(f"refit {name}: tensors {row['tensors']}, stats {stats_equal}, history {row['history_equal']}, "
              f"predict {predict_equal} -> {'IDENTICAL' if row['identical'] else 'DIFFERENT'}")
    return result, ok


def main(before_commit):
    import torch

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        worktree = scratch / "before"
        subprocess.run(["git", "worktree", "add", "-q", "--detach", str(worktree), before_commit], cwd=REPO, check=True)
        try:
            data_dir = (REPO / "data").resolve()
            os.symlink(data_dir, worktree / "data")
            ast_result, ast_ok = compare_ast(worktree)
            fits = {}
            for role, code_dir in [("before", worktree), ("after", REPO)]:
                out_path = scratch / f"{role}.pt"
                subprocess.run([sys.executable, __file__, "fit", str(code_dir), str(out_path)], check=True)
                fits[role] = torch.load(out_path, weights_only=False)
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(worktree)], cwd=REPO, check=True)
    fit_result, fit_ok = compare_fits(fits["before"]["saved"], fits["after"]["saved"])
    after_head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                                text=True).stdout.strip()
    result = {"before_commit": before_commit, "after": f"working tree at {after_head}",
              "runtime": {"torch": fits["after"]["torch"], "threads": fits["after"]["threads"], "device": "cpu"},
              "ast": ast_result, "ast_ok": ast_ok, "refits": fit_result, "refits_ok": fit_ok,
              "all_identical": ast_ok and fit_ok}
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"AST ok: {ast_ok}; refits identical: {fit_ok} -> {OUT_JSON.relative_to(REPO)}")
    sys.exit(0 if result["all_identical"] else 1)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "fit":
        fit(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main(sys.argv[1])
