"""The bootstrap coverage gate (checks/bootstrap_coverage.py, unchanged: same generators,
seed, 1,000 sets, 2,000 resamples, lowest-generator rule) rerun at 24 test trials, the size
of monkeys C's and T's Experiment A test blocks (item 15). Monkey M's gate
(checks/bootstrap_coverage.json, 28 trials) is not touched. Like the original, it gates
R² intervals; the kept-fraction differences it is reported next to are ratios of R², so
their own coverage is not simulated (as for monkey M's H1 blocked-CV CIs).

Usage:  python checks/bootstrap_coverage_24.py     # writes checks/bootstrap_coverage_24.json
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "checks"))
import bootstrap_coverage as gate

OUT_JSON = REPO / "checks" / "bootstrap_coverage_24.json"


def main():
    gate.N_TRIALS = 24          # read as a module global by run_generator
    result = {"seed": gate.SEED, "n_trials": gate.N_TRIALS, "bins_per_trial": gate.BINS_PER_TRIAL,
              "n_targets": gate.N_TARGETS, "n_sets": gate.N_SETS, "n_resamples": gate.N_RESAMPLES,
              "threshold": gate.THRESHOLD, "generators": {}}
    for name, params in gate.GENERATORS.items():
        result["generators"][name] = gate.run_generator(name, params)
    result["coverage_reported"] = min(g["coverage"] for g in result["generators"].values())
    result["below_threshold"] = result["coverage_reported"] < gate.THRESHOLD
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"24 trials: coverage reported (lowest generator) {result['coverage_reported']:.3f}; "
          f"below {gate.THRESHOLD:.0%}: {result['below_threshold']}")


if __name__ == "__main__":
    main()
