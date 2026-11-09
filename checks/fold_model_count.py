"""Item 9's blocked-CV fold models, counted from the model cache (Willa's request of
2026-11-09 msg 98; recorded to a file 2026-11-09). Reads only the cache sidecars.

Counts the plain (unit_dropout 0) fold models, i.e. sidecars whose configuration carries
an excluded-mask hash, by decoder class, seed and fold (the fold is identified by matching
the sidecar's train-mask hash to experiments/folds.py's folds), checks that every key is
distinct and that no key or train mask equals an Experiment A model's, and records when
they were saved and under which decoder source. Fold models of other experiments (the
dropout variants trained by h1_blocked_cv.py) are counted separately.

Usage:  python checks/fold_model_count.py     # writes checks/fold_model_count.json
"""
import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import folds as folds_module
import model_cache
from data import get_session, list_sessions

SESSION_DIR = REPO / "models" / "ses-CO-20140203"
OUT_JSON = REPO / "checks" / "fold_model_count.json"


def main():
    session = get_session(list_sessions().path[0])
    fold_of = {model_cache.index_hash(f.train): f.k for f in folds_module.make_folds(session["trial_ids"])}
    sidecars = [json.loads(p.read_text()) for p in sorted(SESSION_DIR.glob("*.json"))]
    experiment_a = [s for s in sidecars if "excluded_bins_hash" not in s["config"] and "unit_set" not in s["config"]["input"]]
    fold_models = [s for s in sidecars if "excluded_bins_hash" in s["config"]]
    plain = [s for s in fold_models if s["config"]["params"].get("unit_dropout", 0.0) == 0.0]
    dropout = [s for s in fold_models if s["config"]["params"].get("unit_dropout", 0.0) > 0.0]
    by = lambda models: collections.Counter((s["config"]["decoder_class"], s["config"]["seed"],
                                             fold_of.get(s["config"]["train_bins_hash"], "no fold")) for s in models)
    plain_counts = by(plain)
    result = {
        "plain_fold_models": len(plain),
        "expected": "2 decoders x 5 seeds x 5 folds = 50",
        "plain_by_class": dict(collections.Counter(s["config"]["decoder_class"] for s in plain)),
        "plain_each_class_seed_fold_once": all(v == 1 for v in plain_counts.values()) and len(plain_counts) == 50,
        "plain_without_a_fold": sum(1 for k in plain_counts if k[2] == "no fold"),
        "distinct_keys": len({s["key"] for s in plain}),
        "keys_shared_with_experiment_a": len({s["key"] for s in plain} & {s["key"] for s in experiment_a}),
        "train_masks_shared_with_experiment_a": len({s["config"]["train_bins_hash"] for s in plain}
                                                    & {s["config"]["train_bins_hash"] for s in experiment_a}),
        "distinct_excluded_masks": len({s["config"]["excluded_bins_hash"] for s in plain}),
        "saved_at": [min(s["saved_at"] for s in plain), max(s["saved_at"] for s in plain)],
        "decoder_sources": sorted({s["config"]["source"] for s in plain}),
        "experiment_a_models": len(experiment_a),
        "dropout_fold_models (h1_blocked_cv)": len(dropout),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    for k, v in result.items():
        print(f"  {k}: {v}")
    print(f"saved {OUT_JSON}")


if __name__ == "__main__":
    main()
