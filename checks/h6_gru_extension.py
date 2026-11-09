"""H6: continue the frozen-rule-10 extension of the neural GRU hidden size in folds 3 and 5
(Willa, 2026-11-08). Both adopted 128 with large gains, so 128 is now the edge; following
the Wiener precedent, the size is doubled until the next step gains < 0.01 validation
accuracy (seed 0). The GRU is a reported-only decoder: no verdict depends on this.

If a fold adopts a new size, the GRU all-units and thinned M1/PMd classifiers of that fold
are refit (seeds 1-5) and their test predictions replace that fold's in the committed
results/h6_predictions.csv; the pooled GRU Part 1 accuracy (with its CI) and the GRU Part 2
thinned effect are then recomputed. Nothing in results/ is overwritten: the outcome goes to
checks/h6_gru_extension.json.

Usage:  python checks/h6_gru_extension.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import bootstrap
import delay_target as h6
import folds as folds_module
import template_baseline as template
import unit_sets as unit_sets_module
from data import get_session, list_sessions
from decoders import active_units

FOLDS = [3, 5]
START_SIZE = 128
OUT_JSON = REPO / "checks" / "h6_gru_extension.json"


def main():
    session = get_session(list_sessions().path[0])
    table = template.trial_table(session)
    primary = h6.windows(session, table, h6.WINDOW_OFFSET_S)
    trials = [t for t in sorted(table) if len(primary[t]) > 0]
    target = {t: table[t]["target"] for t in trials}
    sets = unit_sets_module.unit_sets(session)
    thinned = [unit_sets_module.thinned_spikes(session["spikes"], p, sets["rates"], j)
               for j, p in enumerate(sets["pairs"])]
    spikes, bin_size = session["spikes"], session["bin_size"]

    with open(REPO / "results" / "h6_predictions.csv") as f:
        committed = list(csv.DictReader(f))
    predictions = {name: {int(r["trial"]): int(float(r[name])) for r in committed if r[name] != ""}
                   for name in committed[0] if name not in ("trial", "target")}

    result = {"folds": {}}
    for fold in folds_module.make_folds(session["trial_ids"]):
        if fold.k not in FOLDS:
            continue
        split = {name: [t for t in trials if t in set(ids)] for name, ids in
                 [("train", fold.train_trials), ("val", fold.val_trials), ("test", fold.test_trials)]}
        y = {name: np.array([target[t] for t in ids]) for name, ids in split.items()}
        keep = np.flatnonzero(active_units(spikes, fold.train, bin_size, h6.MIN_RATE_HZ))
        neural = {k: h6.sequences(spikes[:, keep], primary, ids) for k, ids in split.items()}
        scores = {START_SIZE: h6.fit_gru(neural["train"], y["train"], neural["val"], y["val"], START_SIZE, h6.SELECTION_SEED)[3]}
        size = START_SIZE
        while True:
            nxt = size * 2
            scores[nxt] = h6.fit_gru(neural["train"], y["train"], neural["val"], y["val"], nxt, h6.SELECTION_SEED)[3]
            print(f"fold {fold.k}: hidden {size} val {scores[size]:.3f} -> {nxt} val {scores[nxt]:.3f}")
            if scores[nxt] >= scores[size] + h6.RULE10_MIN_GAIN:
                size = nxt
            else:
                break
        result["folds"][fold.k] = {"val_accuracy": {str(k): v for k, v in scores.items()}, "adopted": size}
        if size == START_SIZE:
            continue
        for seed in h6.SEEDS:
            fitted = h6.fit_gru(neural["train"], y["train"], neural["val"], y["val"], size, seed)
            predictions[f"GRU all units seed {seed}"].update(dict(zip(split["test"], h6.predict_gru(fitted, neural["test"]))))
            for j in range(len(thinned)):
                for area, counts_j in zip(["M1", "PMd"], thinned[j]):
                    seqs = {k: h6.sequences(counts_j, primary, ids) for k, ids in split.items()}
                    fitted = h6.fit_gru(seqs["train"], y["train"], seqs["val"], y["val"], size, seed)
                    predictions[f"GRU {area} thinned {j} seed {seed}"].update(
                        dict(zip(split["test"], h6.predict_gru(fitted, seqs["test"]))))

    scored = sorted(int(r["trial"]) for r in committed)
    correct = lambda name: np.array([predictions[name][t] == target[t] for t in scored])
    counts = bootstrap.resample_counts(len(scored), bootstrap.N_RESAMPLES)
    point, (low, high) = h6.accuracy_ci([correct(f"GRU all units seed {s}") for s in h6.SEEDS], counts)
    n_draws = len(thinned)
    pmd = np.array([[correct(f"GRU PMd thinned {j} seed {s}").mean() for j in range(n_draws)] for s in h6.SEEDS])
    m1 = np.array([[correct(f"GRU M1 thinned {j} seed {s}").mean() for j in range(n_draws)] for s in h6.SEEDS])
    effect, se = h6.paired_area_effect(pmd, m1)
    result.update({"gru_part1": {"point": point, "ci": [low, high]},
                   "gru_part2_thinned": {"effect": effect, "se": se}})
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"adopted sizes {[(k, v['adopted']) for k, v in result['folds'].items()]}; GRU Part 1 {point:.3f} "
          f"[{low:.3f}, {high:.3f}]; GRU Part 2 thinned {effect:+.3f} (2·SE {2 * se:.3f}); saved {OUT_JSON}")


if __name__ == "__main__":
    main()
