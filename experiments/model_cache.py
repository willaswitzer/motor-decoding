"""Model cache keyed by the full configuration, so a cached model can never be loaded for
a run that asks for a different one.

The old cache keyed models by label and seed only (models/<session>/<label>_seed<s>.pt),
so a raw-input GRU, a 0.25 dropout rate or a new hidden size would silently load the
wrong model. Here every cached model has a configuration (cache_config): decoder class,
full params(), the training settings params() leaves out, seed, input spec (smoothing,
minimum rate), target spec (which kinematic variables, how many outputs), session, a hash
of the kept-unit indices, hashes of the training and validation bin masks (the training
data identity: validation too, because early stopping uses it), and the decoder source
fingerprint (a hash of decoders/*.py).

  - The file key hashes everything except the source fingerprint. Any other difference
    means a different file, so the run trains a new model instead of loading.
  - The source fingerprint is stored in a JSON sidecar and checked when loading. A model
    trained under different decoder code is refused, unless docs/source-overrides.json
    accepts that exact old -> new pair (for refactors proven bit-identical; each entry
    names its evidence and is logged in the decision log).
  - The sidecar also records the torch and numpy versions (not part of the key).
"""
import hashlib
import json
import os
import pickletools
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import common
from common import ROOT

DECODER_SOURCE_DIR = ROOT / "decoders"
OVERRIDES_JSON = ROOT / "docs" / "source-overrides.json"
KEY_LENGTH = 12
# Training settings that change the trained model but are not in params().
TRAINING_SETTINGS = ["chunk", "burn_in", "batch", "max_epochs", "patience"]


def source_fingerprint(source_dir=DECODER_SOURCE_DIR):
    """Hash of every decoders/*.py file (name and bytes, in sorted order)."""
    digest = hashlib.sha256()
    for path in sorted(Path(source_dir).glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:KEY_LENGTH]


def index_hash(selection):
    """Hash of a selection given as a boolean mask or as int indices (stored as indices,
    so the two forms of the same selection give the same hash)."""
    selection = np.asarray(selection)
    if selection.dtype == bool:
        selection = np.flatnonzero(selection)
    return hashlib.sha256(selection.astype(np.int64).tobytes()).hexdigest()[:KEY_LENGTH]


def cache_config(decoder, input_spec, target_spec, session_name, kept_units, train, val,
                 source=None, excluded=None):
    """
    Full configuration of an (untrained or trained) deep decoder.
    decoder: a GRUDecoder or TransformerDecoder instance (its settings are read, not its
        weights). input_spec: dict, e.g. {"smooth_sd_bins": 2.5, "min_rate_hz": 0.5}.
    target_spec: dict, e.g. {"variables": ["vx", "vy"]}; a 6-output decoder lists 6.
    session_name: e.g. "ses-CO-20140203". kept_units: mask or indices of the units used.
    train, val [T]: boolean bin masks the model was fit and early-stopped on (CV folds
        and training-set fractions differ here).
    source: decoder source fingerprint; defaults to the current decoders/*.py.
    excluded [T] or None: bins no training chunk could contain (blocked CV). Recorded only
        when given, so configurations without it keep their existing keys.
    """
    training = {}
    for name in TRAINING_SETTINGS:
        training[name] = getattr(decoder, name)
    kept_units = np.asarray(kept_units)
    if kept_units.dtype == bool:
        n_units = int(kept_units.sum())
    else:
        n_units = int(len(kept_units))
    if source is None:
        source = source_fingerprint()
    config = {"decoder_class": type(decoder).__name__, "params": decoder.params(),
              "training": training, "seed": decoder.seed, "input": dict(input_spec),
              "target": dict(target_spec), "session": session_name, "n_units": n_units,
              "kept_units_hash": index_hash(kept_units), "train_bins_hash": index_hash(train),
              "val_bins_hash": index_hash(val), "source": source}
    if excluded is not None:
        config["excluded_bins_hash"] = index_hash(excluded)
    return config


def cache_key(config):
    """Hash of the configuration without the source fingerprint (sorted-key JSON)."""
    keyed = {}
    for name in config:
        if name != "source":
            keyed[name] = config[name]
    text = json.dumps(keyed, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:KEY_LENGTH]


def model_path(directory, label, config):
    """models/<session>/<label>_<key>.pt for this configuration."""
    return Path(directory) / config["session"] / f"{label}_{cache_key(config)}.pt"


PICKLE_STRING_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING",
                     "SHORT_BINSTRING"}


def main_class_references(saved_path):
    """Names of the `__main__` classes that a torch.save file's pickle imports (audit 2026-11-11, H1:
    such a file loads only where `__main__` defines the class)."""
    out = set()
    with zipfile.ZipFile(saved_path) as archive:
        for name in archive.namelist():
            if not name.endswith("data.pkl"):
                continue
            strings = []
            for opcode, arg, _ in pickletools.genops(archive.read(name)):
                if opcode.name in PICKLE_STRING_OPS:
                    strings.append(arg)
                elif opcode.name == "GLOBAL":
                    module, cls = arg.split(" ", 1)
                    if module == "__main__":
                        out.add(cls)
                elif opcode.name == "STACK_GLOBAL" and strings[-2] == "__main__":
                    out.add(strings[-1])
    return sorted(out)


def save_model(model, config, path):
    """Save the model and a JSON sidecar with its configuration and library versions.

    Refuses a model whose pickle names a class defined in `__main__` (the model itself or any
    object it holds; audit 2026-11-11, H1). The file is written under its own name in a temporary
    directory beside the cache file, scanned, and only then moved into place, so a refused model
    never reaches the cache."""
    path = Path(path)
    if type(model).__module__ == "__main__":
        raise ValueError(f"refusing to cache {type(model).__name__} defined in __main__: import the class "
                         f"from its module so the cached file can be loaded anywhere ({path.name})")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".saving-") as scratch:
        staged = Path(scratch) / path.name
        torch.save(model, staged)
        found = main_class_references(staged)
        if found:
            raise ValueError(f"refusing to cache {path.name}: its pickle names __main__ classes {found}")
        os.replace(staged, path)
    sidecar = {"key": cache_key(config), "config": config, "torch": torch.__version__,
               "numpy": np.__version__, "saved_at": datetime.now().isoformat(timespec="seconds")}
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, sort_keys=True))
    common.record_cache_addition(path)          # frozen rule 12: the suite runs at exit


def accepted_overrides(overrides_json=OVERRIDES_JSON):
    """Set of (old source, new source) pairs that docs/source-overrides.json accepts."""
    pairs = set()
    if Path(overrides_json).exists():
        for entry in json.loads(Path(overrides_json).read_text()):
            pairs.add((entry["from_source"], entry["to_source"]))
    return pairs


def load_model(path, expected_config, overrides_json=OVERRIDES_JSON):
    """
    Load a cached model only if its stored configuration matches expected_config.
    Raises ValueError naming the differing fields; a source-only difference is allowed
    when docs/source-overrides.json accepts that exact old -> new pair.
    """
    path = Path(path)
    stored = json.loads(path.with_suffix(".json").read_text())["config"]
    differing = []
    for name in sorted(set(stored) | set(expected_config)):
        if stored.get(name) != expected_config.get(name):
            differing.append(name)

    if differing == ["source"]:
        pair = (stored["source"], expected_config["source"])
        if pair not in accepted_overrides(overrides_json):
            raise ValueError(f"{path.name} was trained under decoder source {pair[0]}, not "
                             f"{pair[1]}: retrain, or add a logged override to {overrides_json}")
    elif len(differing) > 0:
        raise ValueError(f"{path.name}: stored configuration differs in {differing}; refusing to load")
    return torch.load(path, weights_only=False)


def get_or_train(label, config, train, directory, overrides_json=OVERRIDES_JSON):
    """
    The cached model for this configuration, or a newly trained one.
    train: function with no arguments that returns a trained model (called on a miss).
    Returns (model, path, trained) where trained is True on a cache miss. A model file
    without its sidecar, or a sidecar without its model file, raises ValueError.
    """
    path = model_path(directory, label, config)
    sidecar = path.with_suffix(".json")
    # A model file and its sidecar exist together or not at all. Either one alone means
    # a broken cache entry: refuse it rather than retrain over it or load it unchecked.
    if path.exists() and not sidecar.exists():
        raise ValueError(f"{path.name} has no sidecar {sidecar.name}: its configuration "
                         f"cannot be checked; refusing to load")
    if sidecar.exists() and not path.exists():
        raise ValueError(f"{sidecar.name} has no model file {path.name}: refusing to retrain "
                         f"over a broken cache entry")
    if path.exists():
        return load_model(path, config, overrides_json), path, False
    model = train()
    save_model(model, config, path)
    return model, path, True
