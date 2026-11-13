"""FALCON M2 decoder for the official evaluator (spec docs/specs/falcon-m2-v1.md): arms (a), (b) and (c).

The evaluator calls reset(file) at each file's start and predict(one bin of counts) for every bin (M2 is
"continual": on_done is never called). Each step:
  1. the bin joins a buffer of the last L+1 raw bins and is smoothed with the same causal half-Gaussian
     kernel as decoders.causal_gaussian_smooth (same weights, same summation order);
  2. arm (a) and (c): the smoothed bin goes to the model as is (the model z-scores it with its own training
     statistics); arm (b): it first updates a RunningNorm seeded with the model's statistics (N0 = 250),
     is z-scored with it, and is mapped back to the model's input space (falcon_m2_lib.to_model_input);
  3. one GRU step from the carried hidden state (zero at reset), read out in velocity units.
Arm (c): held-out tags use their day's fine-tuned model (the tag-to-day map is checked: 6 tags, 4 models);
held-in tags use arm (a)'s model; any other tag raises.
"""
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
import falcon_m2_lib as lib                       # noqa: E402
from falcon_challenge.interface import BCIDecoder  # noqa: E402

ARMS = ["a", "b", "c"]


def kernel():
    """The causal half-Gaussian weights of decoders.causal_gaussian_smooth at SD 2.5 bins (lag 0 first)."""
    sd = lib.SMOOTH_SD_BINS
    L = int(np.ceil(4 * sd))
    k = np.exp(-0.5 * (np.arange(L + 1) / sd) ** 2)
    k /= k.sum()
    return k


class M2Decoder(BCIDecoder):
    def __init__(self, task_config, arm, base, day_models=None, held_in_tags=None, held_out_tags=None,
                 keep=None, batch_size=1):
        """
        base: arm (a)'s GRUDecoder (also arm (b)'s). day_models: arm (c) only, {day: FineTunedGRU}.
        held_in_tags / held_out_tags: the tags arm (c) accepts (held-in -> base, held-out -> its day).
        keep: channel indices the models read (all 96 unless rule 13 dropped some).
        """
        super().__init__(task_config=task_config, batch_size=batch_size)
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm}")
        self.arm = arm
        self.base = base
        self.day_models = day_models
        self.held_in_tags = held_in_tags
        self.held_out_tags = held_out_tags
        if arm == "c":
            check_tag_map(held_out_tags, day_models)
        n = int(base.net.gru.input_size)
        if keep is None:
            keep = np.arange(n)
        self.keep = np.asarray(keep)
        if len(self.keep) != n:
            raise ValueError(f"model reads {n} channels, keep has {len(self.keep)}")
        self.k = kernel()           # float64 weights on float32 bins, as causal_gaussian_smooth computes them
        self.tags_seen = []
        self.model = None

    def reset(self, dataset_tags=[""]):
        if len(dataset_tags) != 1:
            raise ValueError(f"batch size 1 only, got {len(dataset_tags)} files")
        tag = self._task_config.hash_dataset(Path(dataset_tags[0]).stem)
        self.tags_seen.append(tag)
        self.model = self.model_for(tag)
        self.model.net.eval()
        self.buffer = np.zeros((len(self.k), 96), dtype=np.float32)    # buffer[0] is the newest bin
        self.h = None
        self.norm = None
        if self.arm == "b":
            self.norm = lib.RunningNorm(self.model.x_mu, self.model.x_sd.astype(np.float64) ** 2, lib.N0)

    def model_for(self, tag):
        if self.arm != "c":
            return self.base
        if tag in self.held_out_tags:
            return self.day_models[lib.day_of(tag)]
        if tag in self.held_in_tags:
            return self.base
        raise KeyError(f"arm (c): tag {tag} is neither a known held-out nor a held-in tag")

    def smooth_step(self, counts):
        self.buffer = np.roll(self.buffer, 1, axis=0)
        self.buffer[0] = counts
        out = np.zeros(96, dtype=np.float32)
        for lag in range(len(self.k)):
            out += self.k[lag] * self.buffer[lag]
        return out[self.keep]

    @torch.no_grad()
    def predict(self, neural_observations):
        obs = np.asarray(neural_observations, dtype=np.float32)
        if obs.shape[0] != 1:
            raise ValueError(f"batch size 1 only, got {obs.shape}")
        x = self.smooth_step(obs[0])
        model = self.model
        if self.arm == "b":
            self.norm.update(x)
            x = lib.to_model_input(self.norm.zscore(x), model)
        z = ((x - model.x_mu) / model.x_sd).astype(np.float32)
        out, self.h = model.net(torch.from_numpy(z)[None, None], self.h)
        pred = out[0, 0].numpy() * model.y_sd + model.y_mu
        return pred.astype(np.float32)[None]

    def observe(self, neural_observations):
        self.predict(neural_observations)

    def on_done(self, dones):
        pass


def check_tag_map(held_out_tags, day_models):
    """Arm (c): exactly 6 held-out tags on exactly 4 days, each with a model (standing rule: counts)."""
    if held_out_tags is None or day_models is None:
        raise ValueError("arm (c) needs held_out_tags and day_models")
    if len(held_out_tags) != 6:
        raise ValueError(f"arm (c): {len(held_out_tags)} held-out tags, expected 6")
    days = set()
    for tag in held_out_tags:
        days.add(lib.day_of(tag))
    if len(days) != 4 or len(day_models) != 4:
        raise ValueError(f"arm (c): {len(days)} held-out days and {len(day_models)} models, expected 4 and 4")
    for day in days:
        if day not in day_models:
            raise ValueError(f"arm (c): no model for held-out day {day}")


class M2EnsembleDecoder(BCIDecoder):
    """Arm (d) (spec falcon-m2-v3): per file tag, a list of member models whose velocity outputs are averaged.

    plan = {"tags": {tag: {"models": [model, ...], "mu": array or None, "sd": array or None}},
            "n0": None or int, "keep": channel indices}
    Each step: the bin is smoothed (as M2Decoder); with "mu"/"sd" (joint base kept: per-day z-scoring) it is
    z-scored with the day's statistics (SD below the floor: centred only); then each member runs as in the ladder:
    with n0, its own RunningNorm seeded from the member's statistics at weight n0, updated then applied; without
    n0, static. The members' outputs (float64 sum / count) are the prediction. Unknown tags raise."""

    def __init__(self, task_config, plan, batch_size=1):
        super().__init__(task_config=task_config, batch_size=batch_size)
        self.plan = plan
        self.keep = np.asarray(plan["keep"])
        self.k = kernel()
        self.tags_seen = []
        n_tags = len(plan["tags"])
        if n_tags != 13:
            raise ValueError(f"arm (d) plan has {n_tags} tags, expected 13 (7 held-in, 6 held-out)")

    def reset(self, dataset_tags=[""]):
        if len(dataset_tags) != 1:
            raise ValueError(f"batch size 1 only, got {len(dataset_tags)} files")
        tag = self._task_config.hash_dataset(Path(dataset_tags[0]).stem)
        if tag not in self.plan["tags"]:
            raise KeyError(f"arm (d): unknown tag {tag}")
        self.tags_seen.append(tag)
        self.entry = self.plan["tags"][tag]
        self.buffer = np.zeros((len(self.k), 96), dtype=np.float32)
        self.h = []
        self.norms = []
        for model in self.entry["models"]:
            model.net.eval()
            self.h.append(None)
            if self.plan["n0"] is None:
                self.norms.append(None)
            else:
                self.norms.append(lib.RunningNorm(model.x_mu, model.x_sd.astype(np.float64) ** 2, self.plan["n0"]))

    def smooth_step(self, counts):
        self.buffer = np.roll(self.buffer, 1, axis=0)
        self.buffer[0] = counts
        out = np.zeros(96, dtype=np.float32)
        for lag in range(len(self.k)):
            out += self.k[lag] * self.buffer[lag]
        return out[self.keep]

    @torch.no_grad()
    def predict(self, neural_observations):
        obs = np.asarray(neural_observations, dtype=np.float32)
        if obs.shape[0] != 1:
            raise ValueError(f"batch size 1 only, got {obs.shape}")
        x = self.smooth_step(obs[0])
        if self.entry["mu"] is not None:
            sd = np.where(self.entry["sd"] < lib.SD_FLOOR, 1.0, self.entry["sd"])
            x = ((x - self.entry["mu"]) / sd).astype(np.float32)
        total = np.zeros(2, dtype=np.float64)
        for i in range(len(self.entry["models"])):
            model = self.entry["models"][i]
            xi = x
            if self.norms[i] is not None:
                self.norms[i].update(x)
                xi = lib.to_model_input(self.norms[i].zscore(x), model)
            z = ((xi - model.x_mu) / model.x_sd).astype(np.float32)
            out, self.h[i] = model.net(torch.from_numpy(z)[None, None], self.h[i])
            pred = out[0, 0].numpy() * model.y_sd + model.y_mu
            total = total + pred.astype(np.float32)
        return (total / len(self.entry["models"])).astype(np.float32)[None]

    def observe(self, neural_observations):
        self.predict(neural_observations)

    def on_done(self, dones):
        pass
