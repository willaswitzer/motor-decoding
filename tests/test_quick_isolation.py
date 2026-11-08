"""Gate: a --quick run can never write into the results record or the model cache.

Runs a real `channel_loss_random.py --quick` in a temporary clone of HEAD, so the gate
works whatever state the real working tree is in (a skipped test is easy to stop
noticing). data/ and models/ are copied into the clone as APFS copy-on-write clones
(instant, no extra disk) and made read-only, so the quick run cannot write into a model
cache at all; a write attempt fails the run. The real repo's results.csv, results/,
figures/ and models/ are checksummed before and after and must be byte-identical; the
quick run's outputs must appear in the clone's scratch/quick/, and its verdict line must
carry the "QUICK RUN: NOT A RESULT" prefix.

Usage:  python -m pytest tests/test_quick_isolation.py -v -s      (about a minute)
"""
import hashlib
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
QUICK_PREFIX = "QUICK RUN: NOT A RESULT"
EXPECTED_QUICK_OUTPUTS = ["quick_results.csv", "channel_loss_random_draws.csv",
                          "channel_loss_random_h1.csv", "channel_loss_random.png"]


def checksums(repo):
    """{repo-relative path: sha256} for results.csv and every file under results/,
    figures/ and models/."""
    paths = [repo / "results.csv"]
    for folder in ["results", "figures", "models"]:
        for path in sorted((repo / folder).rglob("*")):
            if path.is_file():
                paths.append(path)
    sums = {}
    for path in paths:
        sums[str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return sums


def run(command, cwd):
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True)


def test_quick_run_writes_nothing_into_the_record_or_the_model_cache(tmp_path):
    before = checksums(REPO)

    # A clean clone of HEAD, with read-only copy-on-write clones of data/ and models/.
    clone = tmp_path / "clone"
    assert run(["git", "clone", "-q", "--no-hardlinks", str(REPO), str(clone)], tmp_path).returncode == 0
    for folder in ["data", "models"]:
        copied = run(["cp", "-cR", str(REPO / folder), str(clone / folder)], tmp_path)
        assert copied.returncode == 0, copied.stderr
        assert run(["chmod", "-R", "a-w", str(clone / folder)], tmp_path).returncode == 0

    try:
        # Prove the clone's model cache really is read-only, not merely unwritten.
        try:
            (clone / "models" / "write_probe.txt").write_text("probe")
            cache_read_only = False
        except PermissionError:
            cache_read_only = True
        print(f"\nclone models/ read-only (write raises PermissionError): {cache_read_only}")
        assert cache_read_only
        quick = run([PYTHON, "experiments/channel_loss_random.py", "--quick"], clone)
    finally:
        # Make the clone removable again, whatever happened.
        for folder in ["data", "models"]:
            run(["chmod", "-R", "u+w", str(clone / folder)], tmp_path)

    print(f"\nquick run exit code {quick.returncode}")
    verdict_lines = []
    for line in quick.stdout.splitlines():
        if "verdict" in line:
            verdict_lines.append(line.strip())
    print("verdict line:", verdict_lines)
    assert quick.returncode == 0, quick.stderr[-2000:]
    assert len(verdict_lines) == 1 and verdict_lines[0].startswith(QUICK_PREFIX)

    # Outputs only in the clone's scratch/quick/.
    quick_dir = clone / "scratch" / "quick"
    written = sorted(path.name for path in quick_dir.iterdir())
    print("clone scratch/quick:", written)
    for name in EXPECTED_QUICK_OUTPUTS:
        assert name in written
    clone_status = run(["git", "status", "--porcelain"], clone).stdout
    print(f"clone git status (tracked or untracked changes outside ignored paths): {clone_status!r}")
    assert clone_status == ""

    # The real repo's record and model cache are byte-identical.
    after = checksums(REPO)
    changed = []
    for path in sorted(set(before) | set(after)):
        if before.get(path) != after.get(path):
            changed.append(path)
    print(f"real repo files checksummed: {len(before)}; changed: {changed}")
    assert changed == []
