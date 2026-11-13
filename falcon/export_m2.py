"""FALCON M2 model export and its gate (spec docs/specs/falcon-m2-v2.md, "Model exports").

Images run numpy < 2, and the cached models are pickles written under numpy 2, so each GRU is shipped as an
export: its network state_dict (torch tensors only, `<name>.pt`) and its settings and z-score statistics as JSON
(`<name>.json`), loaded by ExportedGRU (the network is decoders.rnn._Net, unchanged). A manifest lists every file
with its sha256.

  export   python falcon/export_m2.py export --out DIR
           arms (a)/(b): the held-in base GRU, seed 1, all channels; arm (c): its 4 held-out day models (seed 1).
           Exactly 5 models (checked).
  predict  python falcon/export_m2.py predict --exports DIR --out FILE.npz     (any environment, numpy 1 or 2)
           the exported models' predictions: arm (a) and (b) on the 7 minival files (streaming, as the evaluator
           runs them), arm (c)'s day models on their held-out calibration files (offline).
  gate     python falcon/export_m2.py gate --exports DIR --predictions FILE.npz [FILE.npz ...]
           the cached models' predictions on the same files; every array must match to 1e-6, and the number of
           arrays compared must be the expected count.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
while not (REPO / "decoders").is_dir():          # the repo root: the first parent holding decoders/
    if REPO == REPO.parent:
        raise RuntimeError("repo root (with decoders/) not found above this file")
    REPO = REPO.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "falcon"))
import falcon_m2_lib as lib                 # noqa: E402
from decoders.rnn import _Net               # noqa: E402

TOL = 1e-6
N_MODELS = 5
STATS = ["x_mu", "x_sd", "y_mu", "y_sd"]


class ExportedGRU:
    """A GRU loaded from an export; the attributes and predict() of a fitted GRUDecoder that the decoder uses."""

    def __init__(self, directory, name):
        meta = json.loads((Path(directory) / f"{name}.json").read_text())
        self.meta = meta
        self.hidden, self.n_layers, self.dropout = meta["hidden"], meta["n_layers"], meta["dropout"]
        self.net = _Net(meta["n_in"], self.hidden, self.n_layers, self.dropout)
        state = torch.load(Path(directory) / f"{name}.pt", weights_only=True)
        self.net.load_state_dict(state)
        self.net.eval()
        for key in STATS:
            setattr(self, key, np.asarray(meta[key], dtype=np.float32))

    @torch.no_grad()
    def predict(self, X, rows=None, block=5000):
        """As decoders.rnn.GRUDecoder.predict."""
        self.net.eval()
        Xz = torch.from_numpy(((X - self.x_mu) / self.x_sd).astype(np.float32))[None]
        h, out = None, []
        for s in range(0, Xz.shape[1], block):
            p, h = self.net(Xz[:, s:s + block], h)
            out.append(p[0])
        pred = torch.cat(out).numpy() * self.y_sd + self.y_mu
        pred = pred.astype(np.float32)
        if rows is None:
            return pred
        return pred[rows]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cached_models():
    """The cached models to export: {name: (model, cache key)} (repo environment only)."""
    import falcon_m2 as fm
    selection = json.loads(fm.SELECTION_JSON.read_text())
    hidden, lr = selection["hidden"]["choice"], selection["lr"]["choice"]
    held_in = fm.load_split("held_in_calib")
    held_out = fm.by_day(fm.load_split("held_out_calib"))
    base, key, trained = fm.base_model(held_in, hidden, lib.SUBMIT_SEED, "all", "heldin-all")
    if trained:
        raise RuntimeError("the held-in base was not in the cache; refusing to export a newly trained model")
    out = {"base": (base, key)}
    for day in lib.HELD_OUT_DAYS:
        ft, ft_key, trained = fm.fine_tuned(base, key, held_out[day], lr, lib.SUBMIT_SEED, "all", f"day-{day}")
        if trained:
            raise RuntimeError(f"day model {day} was not in the cache")
        out[f"day-{day}"] = (ft, ft_key)
    return out


def write_model(model, out_dir, name):
    """One model's export: <name>.pt (state_dict, tensors only) and <name>.json (settings and statistics)."""
    out_dir = Path(out_dir)
    torch.save(model.net.state_dict(), out_dir / f"{name}.pt")
    meta = {"hidden": model.hidden, "n_layers": model.n_layers, "dropout": model.dropout,
            "n_in": int(model.net.gru.input_size)}
    for stat in STATS:
        meta[stat] = np.asarray(getattr(model, stat), dtype=np.float32).tolist()
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1) + "\n")


def write_manifest(out_dir, expected_files, models=None):
    """manifest.json with every other file's sha256; fails unless there are exactly expected_files. Returns the
    manifest's own sha256."""
    out_dir = Path(out_dir)
    manifest = {"models": models or {}, "files": {}}
    for path in sorted(out_dir.glob("*")):
        if path.name != "manifest.json":
            manifest["files"][path.name] = sha256(path)
    if len(manifest["files"]) != expected_files:
        raise RuntimeError(f"{len(manifest['files'])} export files, expected {expected_files}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return sha256(out_dir / "manifest.json")


def export(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = cached_models()
    if len(models) != N_MODELS:
        raise RuntimeError(f"{len(models)} models, expected {N_MODELS}")
    keys = {}
    for name in models:
        model, key = models[name]
        write_model(model, out_dir, name)
        keys[name] = key
    inputs = json.loads((REPO / "checks" / "falcon_m2_inputs.json").read_text())
    tags = {"held_in": inputs["tags"]["held_in_calib"], "held_out": inputs["tags"]["held_out_calib"]}
    if len(tags["held_in"]) != 7 or len(tags["held_out"]) != 6:
        raise RuntimeError(f"tags: {len(tags['held_in'])} held-in, {len(tags['held_out'])} held-out; expected 7 and 6")
    (out_dir / "tags.json").write_text(json.dumps(tags, indent=1) + "\n")
    write_manifest(out_dir, 2 * N_MODELS + 1, keys)
    print(f"exported {len(models)} models, {2 * N_MODELS + 1} files")


def verify_manifest(directory, expected_files):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    checked = 0
    for name, digest in manifest["files"].items():
        if sha256(directory / name) != digest:
            raise RuntimeError(f"{name}: sha256 differs from the manifest")
        checked = checked + 1
    if checked != expected_files:
        raise RuntimeError(f"checked {checked} export files, expected {expected_files}")
    return manifest


def load_plan(directory):
    """Arm (d)'s export as an M2EnsembleDecoder plan (plan.json + the member models)."""
    directory = Path(directory)
    meta = json.loads((directory / "plan.json").read_text())
    n_models = len(list(directory.glob("*.pt")))
    verify_manifest(directory, 2 * n_models + 1)
    cache = {}
    tags = {}
    for tag, entry in meta["tags"].items():
        members = []
        for name in entry["models"]:
            if name not in cache:
                cache[name] = ExportedGRU(directory, name)
            members.append(cache[name])
        mu, sd = None, None
        if entry["mu"] is not None:
            mu = np.asarray(entry["mu"], dtype=np.float64)
            sd = np.asarray(entry["sd"], dtype=np.float64)
        tags[tag] = {"models": members, "mu": mu, "sd": sd, "day": entry["day"]}
    return {"tags": tags, "n0": meta["n0"], "keep": np.asarray(meta["keep"])}


def load_exports(directory):
    """(models by name, {"held_in": tags, "held_out": tags}) from an arms (a)-(c) export, manifest checked."""
    manifest = verify_manifest(directory, 2 * N_MODELS + 1)
    tags = json.loads((Path(directory) / "tags.json").read_text())
    models = {}
    for name in manifest["models"]:
        models[name] = ExportedGRU(directory, name)
    return models, tags


def stream(model, arm, counts):
    """Bin-by-bin predictions as falcon/decode_m2.M2Decoder makes them in the evaluator."""
    import decode_m2

    class Tag:
        def hash_dataset(self, stem):
            return stem
    dec = decode_m2.M2Decoder(Tag(), arm, model)
    dec.reset(["x"])
    out = np.zeros((len(counts), 2), dtype=np.float32)
    for t in range(len(counts)):
        out[t] = dec.predict(counts[t:t + 1])[0]
    return out


def load_file_list(split):
    out = []
    for path in lib.list_files(split):
        out.append(lib.load_file(path))
    return out


def predictions(models):
    """{label: array}: arms (a) and (b) streamed on the 7 minival files; each day model offline on its day's
    held-out calibration files."""
    out = {}
    for rec in load_file_list("minival"):
        for arm in ("a", "b"):
            out[f"{arm}|{rec['tag']}"] = stream(models["base"], arm, rec["counts"])
    for rec in load_file_list("held_out_calib"):
        out[f"c|{rec['tag']}"] = models[f"day-{rec['day']}"].predict(rec["X"])
    return out


def gate(exports_dir, prediction_files):
    cached = {}
    for name, (model, key) in cached_models().items():
        cached[name] = model
    expected = predictions(cached)
    if len(expected) != 2 * 7 + 6:
        raise RuntimeError(f"{len(expected)} reference arrays, expected 20")
    for f in prediction_files:
        got = np.load(f)
        compared, worst = 0, 0.0
        for label in expected:
            diff = float(np.abs(got[label] - expected[label]).max())
            worst = max(worst, diff)
            if diff > TOL:
                raise RuntimeError(f"{f}: {label} differs by {diff} > {TOL}")
            compared = compared + 1
        if compared != 20 or len(got.files) != 20:
            raise RuntimeError(f"{f}: compared {compared} of 20 arrays ({len(got.files)} in file)")
        print(f"PASS {Path(f).name}: {compared} of 20 arrays within {TOL} (max abs diff {worst:.3g})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["export", "predict", "gate"])
    ap.add_argument("--out")
    ap.add_argument("--exports")
    ap.add_argument("--predictions", nargs="+")
    a = ap.parse_args()
    if a.command == "export":
        export(a.out)
    elif a.command == "predict":
        preds = predictions(load_exports(a.exports)[0])
        np.savez(a.out, **preds)
        print(f"wrote {len(preds)} prediction arrays under numpy {np.__version__}")
    else:
        gate(a.exports, a.predictions)


if __name__ == "__main__":
    main()
