"""A non-quick run writes to results/, never to scratch/quick (2026-11-08: the first full
uncertainty_bootstrap run wrote to scratch/quick because quick_path() was applied
unconditionally; fixed in 9e965f6).

Static check over every experiments/*.py: each use of quick_path(...) or QUICK_DIR must
sit inside an `if` (statement or conditional expression) whose test names a quick flag
(`quick`, `args.quick`), so it can only take effect in a --quick run. (common.py, which
defines both, is exempt.) A full behavioural run of every script would take hours; the
quick-run side is covered by tests/test_quick_isolation.py.

Mutant: the same check applied to the pre-fix uncertainty_bootstrap.py (git 018daa4)
must fail.

Usage:  python -m pytest tests/test_output_routing.py -v -s
"""
import ast
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def mentions_quick(node):
    return any((isinstance(n, ast.Name) and n.id == "quick")
               or (isinstance(n, ast.Attribute) and n.attr == "quick") for n in ast.walk(node))


def unguarded_uses(source):
    """Line numbers of quick_path / QUICK_DIR uses not under a quick condition."""
    tree = ast.parse(source)
    parents = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    bad = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Name) and node.id in ("quick_path", "QUICK_DIR")):
            continue
        if isinstance(parents.get(node), ast.alias) or isinstance(node.ctx, ast.Store):
            continue
        guarded = False
        child, parent = node, parents.get(node)
        while parent is not None:
            if isinstance(parent, (ast.If, ast.IfExp)) and child is not parent.test \
                    and mentions_quick(parent.test):
                # Only the branch taken when quick is true counts as guarded.
                in_body = child in (parent.body if isinstance(parent, ast.If) else [parent.body])
                if in_body:
                    guarded = True
                    break
            child, parent = parent, parents.get(parent)
        if not guarded:
            bad.append(node.lineno)
    return bad


def test_every_quick_routing_is_guarded():
    found = {}
    for path in sorted((REPO / "experiments").glob("*.py")):
        if path.name == "common.py":
            continue
        bad = unguarded_uses(path.read_text())
        if bad:
            found[path.name] = bad
    print(f"\nunguarded quick routing: {found or 'none'}")
    assert found == {}


def test_check_catches_the_pre_fix_script():
    old = subprocess.run(["git", "show", "018daa4:experiments/uncertainty_bootstrap.py"],
                         cwd=REPO, capture_output=True, text=True, check=True).stdout
    bad = unguarded_uses(old)
    print(f"\npre-fix uncertainty_bootstrap.py unguarded lines: {bad}")
    assert len(bad) > 0
