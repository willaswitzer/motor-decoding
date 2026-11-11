"""Fingerprints of the item 10 MLP models, for a bit-for-bit retraining check (Willa, 2026-11-11:
"MLP: retrain").

The first 15 MLP models were pickled as `__main__.MLPDecoder` and are deleted before retraining. Their
weights are recorded first, so the retrained models can be compared with them:

  python checks/mlp_model_fingerprints.py --record    # old models -> checks/mlp_model_fingerprints_old.json
  python checks/mlp_model_fingerprints.py --compare   # new models vs that file -> checks/mlp_model_fingerprints.json

Each model is identified by (unit set, width, seed) from its sidecar. Its fingerprint is the SHA-256 of
every network tensor and of the standardization statistics (mu, sd, y_mu, y_sd), plus val R², the
epochs run and the validation history. Equal fingerprints mean equal predictions. Read-only on models/.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "experiments"), str(REPO)]
import mlp_decoder

SESSION_DIR = REPO / "models" / "ses-CO-20140203"
OLD_JSON = REPO / "checks" / "mlp_model_fingerprints_old.json"
OUT_JSON = REPO / "checks" / "mlp_model_fingerprints.json"


def array_sha(values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(np.ascontiguousarray(np.asarray(value, dtype=np.float64)).tobytes())
    return digest.hexdigest()[:16]


def identity(config):
    unit_set = config["input"]["unit_set"]
    variant = "all units"
    if unit_set.get("deduplicated"):
        variant = "without duplicates (rule 13)"
    return f"{variant} | width {config['params']['hidden']} | seed {config['seed']}"


def fingerprint(path):
    model = torch.load(path, weights_only=False)
    tensors = []
    for value in model.net.state_dict().values():
        tensors.append(value.numpy())
    return {"file": path.name,
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
            "weights_sha": array_sha(tensors),
            "standardization_sha": array_sha([model.mu, model.sd, model.y_mu, model.y_sd]),
            "val_r2": float(model.val_r2),
            "epochs_run": int(model.epochs_run),
            "history_sha": array_sha([model.history])}


def our_models():
    """{identity: model path} for every cached MLP of the mlp_control experiment."""
    out = {}
    for sidecar in sorted(SESSION_DIR.glob("MLP_*.json")):
        config = json.loads(sidecar.read_text())["config"]
        if config["input"].get("unit_set", {}).get("experiment") == "mlp_control":
            out[identity(config)] = sidecar.with_suffix(".pt")
    return out


def record():
    # The old files name the class `__main__.MLPDecoder`. Alias it for this read only.
    sys.modules["__main__"].MLPDecoder = mlp_decoder.MLPDecoder
    rows = {}
    for name, path in our_models().items():
        rows[name] = fingerprint(path)
    OLD_JSON.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    print(f"recorded {len(rows)} old models -> {OLD_JSON.relative_to(REPO)}")


def compare():
    old = json.loads(OLD_JSON.read_text())
    new = {}
    for name, path in our_models().items():
        new[name] = fingerprint(path)
    rows = []
    for name in sorted(set(old) | set(new)):
        row = {"model": name, "in_old": name in old, "in_new": name in new}
        if name in old and name in new:
            for field in ["weights_sha", "standardization_sha", "val_r2", "epochs_run", "history_sha"]:
                row[f"{field}_equal"] = old[name][field] == new[name][field]
            row["identical"] = all(row[f"{f}_equal"] for f in ["weights_sha", "standardization_sha",
                                                                  "val_r2", "epochs_run", "history_sha"])
        else:
            row["identical"] = False
        rows.append(row)
    n_identical = sum(1 for r in rows if r["identical"])
    summary = {"n_old": len(old), "n_new": len(new), "n_identical": n_identical, "rows": rows,
               "new": new}
    OUT_JSON.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"{n_identical} of {len(rows)} models bit-identical (old {len(old)}, new {len(new)}) "
          f"-> {OUT_JSON.relative_to(REPO)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    if args.record:
        record()
    else:
        compare()
