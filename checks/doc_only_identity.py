"""Proof that a documentation-only edit to decoders/ changes no behavior (2026-11-08,
readability batch A: docstrings and comments only).

  1. AST: for every decoders/*.py, the abstract syntax tree with docstrings removed
     (comments never reach the AST) must be identical before and after.
  2. Refit: the same short same-seed fits as checks/refactor_bit_identity.py (synthetic
     Poisson spikes, GRU with and without unit dropout, Transformer with unit dropout),
     each in a fresh plain Python process, with the before and after decoders/; every
     state_dict tensor must be bit-identical.

Usage:  python checks/doc_only_identity.py <dir containing the BEFORE decoders/ package>
        (compares against this repo's current decoders/; writes checks/doc_only_identity.json)
"""
import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
BEFORE_ROOT = Path(sys.argv[1]).resolve()
OUT_JSON = REPO / "checks" / "doc_only_identity.json"
REFIT_SCRIPT = REPO / "checks" / "refactor_bit_identity.py"


def without_docstrings(source):
    """ast.dump of the module with every module, class and function docstring removed."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:]
    return ast.dump(tree, include_attributes=False)


result = {"ast": {}, "refit": {}}
all_identical = True
for after_path in sorted((REPO / "decoders").glob("*.py")):
    before_path = BEFORE_ROOT / "decoders" / after_path.name
    same = without_docstrings(before_path.read_text()) == without_docstrings(after_path.read_text())
    result["ast"][after_path.name] = same
    if not same:
        all_identical = False
    print(f"AST without docstrings identical: {after_path.name}: {same}")

with tempfile.TemporaryDirectory() as scratch:
    saved = {}
    for role, code_dir in [("before", BEFORE_ROOT), ("after", REPO)]:
        out_path = Path(scratch) / f"{role}.pt"
        subprocess.run([sys.executable, str(REFIT_SCRIPT), "fit", str(code_dir), str(out_path)], check=True)
        saved[role] = torch.load(out_path, weights_only=False)
    result["runtime"] = {"torch": saved["after"]["torch"], "threads": saved["after"]["threads"],
                         "device": saved["after"]["device"]}
    for config in saved["before"]["weights"]:
        before = saved["before"]["weights"][config]
        after = saved["after"]["weights"][config]
        n_equal = 0
        for key in before:
            if torch.equal(before[key], after[key]):
                n_equal += 1
        result["refit"][config] = f"{n_equal}/{len(before)}"
        if n_equal != len(before):
            all_identical = False
        print(f"refit {config}: {n_equal}/{len(before)} tensors bit-identical")

result["all_identical"] = all_identical
OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
print(f"all identical: {all_identical}; saved {OUT_JSON}")
