"""Mutation check for tests/test_phase2_verdicts.py (audit 2026-11-11, M1: four mutants, S1-S4,
survived the suite). Each mutant is applied to a throwaway copy of the code (never the repo), the
verdict tests run on that copy, and the mutant must make them fail.

Usage:  python checks/verdict_mutants.py      # writes checks/verdict_mutants.json; exit 1 if any survives
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "checks" / "verdict_mutants.json"
TEST = "tests/test_phase2_verdicts.py"
MUTANTS = [
 ("S1 replication joint: no draw pairing", "experiments/replication_retrain.py",
  "per_resample = diff[:, resample, np.arange(bootstrap.N_RESAMPLES)[:, None]].mean((0, 2))", "per_resample = diff.mean((0, 1))"),
 ("S1b replication joint: draw resample shared across trial resamples", "experiments/replication_retrain.py",
  "per_resample = diff[:, resample, np.arange(bootstrap.N_RESAMPLES)[:, None]].mean((0, 2))", "per_resample = diff[:, resample[0]].mean((0, 1))"),
 ("S2 mechanism Part A and->or", "experiments/dropout_mechanism.py",
  '"passes": bool(diffs.mean() > 2 * se and lo > 0)}', '"passes": bool(diffs.mean() > 2 * se or lo > 0)}'),
 ("S2b mechanism Part B and->or", "experiments/dropout_mechanism.py",
  '"two_se": float(2 * se_b), "passes": bool(lo > 0 and seed_slopes.mean() > 2 * se_b)}', '"two_se": float(2 * se_b), "passes": bool(lo > 0 or seed_slopes.mean() > 2 * se_b)}'),
 ("S3 impulse Part A and->or", "experiments/impulse_response.py",
  '"passes": bool(lo > 0 and diffs.mean() > 2 * se)}', '"passes": bool(lo > 0 or diffs.mean() > 2 * se)}'),
 ("S3b impulse Part B and->or", "experiments/impulse_response.py",
  '"passes": bool(lo > 0 and seed_slopes.mean() > 2 * se_b)}', '"passes": bool(lo > 0 or seed_slopes.mean() > 2 * se_b)}'),
 ("S3c impulse inconclusive at 1 censored seed", "experiments/impulse_response.py",
  'if res["plain_censored_seeds"] >= 2:', 'if res["plain_censored_seeds"] >= 1:'),
 ("S4 electrode joint: no draw pairing", "checks/electrode_loss_joint_ci.py",
  "joint_effects = diff[:, draw_resample, np.arange(B)[:, None]].mean((0, 2))", "joint_effects = diff.mean((0, 1))"),
 ("S5 replication verdict all->any", "experiments/replication_retrain.py",
  "ok = all(bool(s[(s.decoder == lab)", "ok = any(bool(s[(s.decoder == lab)"),
 ("S6 replication verdict reads rule 13", "experiments/replication_retrain.py",
  "verdict[monkey] = {\"replicates\": ok,", "verdict[monkey] = {\"replicates\": ok and ok13,"),
]


def run_tests(copy):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", TEST], cwd=copy,
                       capture_output=True, text=True)
    return r.returncode, r.stdout.strip().splitlines()[-1]


def main():
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp)
        for name in ["experiments", "checks", "decoders"]:
            shutil.copytree(REPO / name, copy / name, ignore=shutil.ignore_patterns("__pycache__"))
        for path in REPO.glob("*.py"):
            if path.name != "conftest.py":                 # no suite log for these partial runs
                shutil.copy(path, copy / path.name)
        (copy / "tests").mkdir()
        shutil.copy(REPO / TEST, copy / TEST)
        code, last = run_tests(copy)
        rows.append({"mutant": "none (unmutated)", "tests_fail": code != 0, "pytest": last})
        for name, rel, old, new in MUTANTS:
            path = copy / rel
            original = path.read_text()
            assert original.count(old) == 1, (name, old)
            path.write_text(original.replace(old, new))
            code, last = run_tests(copy)
            path.write_text(original)
            rows.append({"mutant": name, "file": rel, "tests_fail": code != 0, "pytest": last})
            print(f"{'CAUGHT  ' if code else 'SURVIVED'} {name}: {last}", flush=True)
    survived = [r["mutant"] for r in rows[1:] if not r["tests_fail"]]
    ok = not rows[0]["tests_fail"] and not survived
    OUT.write_text(json.dumps({"unmutated_pass": not rows[0]["tests_fail"], "n_mutants": len(rows) - 1,
                               "survived": survived, "rows": rows}, indent=2) + "\n")
    print(f"unmutated: {rows[0]['pytest']}; {len(rows) - 1 - len(survived)} of {len(rows) - 1} caught -> "
          f"{OUT.relative_to(REPO)}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
