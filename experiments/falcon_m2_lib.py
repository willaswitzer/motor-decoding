"""Shared pieces for FALCON M2 (spec docs/specs/falcon-m2-v1.md, frozen 2026-11-12, sha256 204f36f59e6a).

Data come from the falcon-challenge checkout (~/falcon-challenge/data/m2), read with its own loader
(falcon_challenge.dataloaders.load_nwb): 96 threshold-crossing channels, 20 ms bins, 2 finger velocities.
Nothing here touches data.py (frozen rule 11) or decoders/ (imported unchanged).

  - Files, tags and days: FalconConfig.hash_dataset gives each file's tag (e.g. Run1_20201019); its day
    is the date part.
  - Inputs: each file's counts are causally smoothed on their own (decoders.causal_gaussian_smooth,
    SD 2.5 bins), so every file starts from zero history, as in the evaluator.
  - Stacks: several files (or file parts) are concatenated with one excluded gap bin between them, so no
    training chunk spans two files (GRUDecoder.fit's `excluded`).
  - Arm (b): RunningNorm, a causal per-channel running mean and SD (Welford, no forgetting), seeded with
    the model's own training statistics at weight N0 = 250 bins. Each bin first updates the statistics,
    then is z-scored with them. An SD below 1e-3 gives z-score 0.
  - Arm (c): FineTunedGRU, a GRUDecoder whose network starts from a base model's weights (warm start).
  - Score: FALCON's variance-weighted R² (sklearn r2_score, multioutput='variance_weighted') on
    eval-mask bins.
"""
import copy
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))
from decoders import causal_gaussian_smooth      # noqa: E402
from decoders.rnn import GRUDecoder              # noqa: E402

FALCON_ROOT = Path.home() / "falcon-challenge"
DATA_ROOT = FALCON_ROOT / "data"                  # EVAL_DATA_PATH for the local evaluator
M2_ROOT = DATA_ROOT / "m2"
HELD_IN_DAYS = ["20201019", "20201020", "20201027", "20201028"]
HELD_OUT_DAYS = ["20201030", "20201118", "20201119", "20201124"]
EXPECTED_FILES = {"held_in_calib": 7, "held_out_calib": 6, "minival": 7}

SMOOTH_SD_BINS = 2.5
BASE_TRAIN_FRAC = 0.85     # first 85% of each training file trains, the last 15% stops early
ADAPT_FRAC = 0.10          # simulated held-out day: first 10% of each file adapts, the rest is scored
FT_TRAIN_FRAC = 0.80       # fine-tuning: first 80% of each calibration part trains, the last 20% stops early
N0 = 250                   # arm (b): prior weight in bins (5 s), fixed in advance
SD_FLOOR = 1e-3
GRU_GRID = [128, 256, 512]
LR_GRID = [1e-4, 3e-4, 1e-3]
FT_MAX_EPOCHS = 30
FT_PATIENCE = 5
TIE_MARGIN = 0.01          # a tie within 0.01 goes to the smaller value
RULE10_GAIN = 0.01         # frozen rule 10
SELECTION_SEED = 0         # frozen rule 9: never reported
SEEDS = [1, 2, 3, 4, 5]
SUBMIT_SEED = 1
BOOT_N = 2000
BOOT_BLOCK = 50
BOOT_SEED = 0
TARGET_SPEC = {"variables": ["finger_vel_0", "finger_vel_1"], "source": "falcon_challenge.load_nwb"}


# ------------------------------------------------------------------ files

def task_config():
    from falcon_challenge.config import FalconConfig, FalconTask
    return FalconConfig(task=FalconTask.m2)


def list_files(split):
    """Sorted NWB paths of one split; fails unless the count is the expected one."""
    paths = sorted((M2_ROOT / split).glob("*.nwb"))
    if len(paths) != EXPECTED_FILES[split]:
        raise RuntimeError(f"{split}: found {len(paths)} files, expected {EXPECTED_FILES[split]}")
    return paths


def tag_of(path):
    return task_config().hash_dataset(Path(path).stem)


def day_of(tag):
    return tag.split("_")[-1]


def load_file(path):
    """One file: tag, day, raw counts, smoothed inputs, velocity and eval mask."""
    from falcon_challenge.config import FalconTask
    from falcon_challenge.dataloaders import load_nwb
    neural, cov, trial_change, eval_mask = load_nwb(path, dataset=FalconTask.m2)
    tag = tag_of(path)
    counts = np.asarray(neural, dtype=np.float32)
    return {"path": Path(path), "tag": tag, "day": day_of(tag), "counts": counts,
            "X": causal_gaussian_smooth(counts, SMOOTH_SD_BINS), "y": np.asarray(cov, dtype=np.float32),
            "eval_mask": np.asarray(eval_mask, dtype=bool)}


def part(record, start, stop):
    """Bins [start, stop) of a file as a file of its own: its counts are smoothed again from zero, as a
    separate file would be in the evaluator."""
    counts = record["counts"][start:stop]
    return {"path": record["path"], "tag": record["tag"], "day": record["day"], "counts": counts,
            "X": causal_gaussian_smooth(counts, SMOOTH_SD_BINS), "y": record["y"][start:stop],
            "eval_mask": record["eval_mask"][start:stop], "span": [int(start), int(stop)]}


def split_at(record, frac):
    """(first part, second part) of a file, split at round(frac * T) bins in time order."""
    T = len(record["y"])
    cut = int(round(frac * T))
    return part(record, 0, cut), part(record, cut, T)


# ------------------------------------------------------------------ stacks

def stack(segments, keep):
    """
    Concatenate segments (each a dict with X, y and boolean masks "train" and "val" over its bins) with one
    gap bin between neighbours. Returns X [T, len(keep)], y, train, val, excluded (gap bins), and bounds,
    the (start, stop) of each segment in the stack.
    """
    xs, ys, trains, vals, excl, bounds = [], [], [], [], [], []
    position = 0
    first = True
    for seg in segments:
        if not first:
            xs.append(np.zeros((1, len(keep)), dtype=np.float32))
            ys.append(np.zeros((1, 2), dtype=np.float32))
            trains.append(np.zeros(1, dtype=bool))
            vals.append(np.zeros(1, dtype=bool))
            excl.append(np.ones(1, dtype=bool))
            position = position + 1
        first = False
        n = len(seg["y"])
        xs.append(seg["X"][:, keep])
        ys.append(seg["y"])
        trains.append(seg["train"])
        vals.append(seg["val"])
        excl.append(np.zeros(n, dtype=bool))
        bounds.append((position, position + n))
        position = position + n
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(trains), np.concatenate(vals),
            np.concatenate(excl), bounds)


def train_val_segments(records, train_frac):
    """Each file as one segment: its first round(train_frac * T) bins train and the rest stop early (time
    order), eval-mask bins only."""
    segments = []
    for rec in records:
        T = len(rec["y"])
        cut = int(round(train_frac * T))
        train = np.zeros(T, dtype=bool)
        train[:cut] = True
        train = train & rec["eval_mask"]
        val = np.zeros(T, dtype=bool)
        val[cut:] = True
        val = val & rec["eval_mask"]
        seg = dict(rec)
        seg["train"] = train
        seg["val"] = val
        segments.append(seg)
    return segments


# ------------------------------------------------------------------ arm (b)

class RunningNorm:
    """Causal per-channel running mean and variance (Welford), seeded with a prior (mean mu0, variance
    var0) at weight n0 bins. update(x) adds one bin; zscore(x) uses the current statistics."""

    def __init__(self, mu0, var0, n0):
        self.count = float(n0)
        self.mean = np.asarray(mu0, dtype=np.float64).copy()
        self.m2 = float(n0) * np.asarray(var0, dtype=np.float64)

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.count = self.count + 1.0
        delta = x - self.mean
        self.mean = self.mean + delta / self.count
        self.m2 = self.m2 + delta * (x - self.mean)

    def sd(self):
        return np.sqrt(np.maximum(self.m2 / self.count, 0.0))

    def zscore(self, x):
        x = np.asarray(x, dtype=np.float64)
        sd = self.sd()
        z = np.zeros_like(x)
        ok = sd >= SD_FLOOR
        z[ok] = (x[ok] - self.mean[ok]) / sd[ok]
        return z


def to_model_input(z, model):
    """Map z-scores to the input a GRUDecoder z-scores back to z: x' = z * x_sd + x_mu."""
    return (z * model.x_sd + model.x_mu).astype(np.float32)


def online_normalized(X, model, n0=N0):
    """Arm (b) offline: every bin of X (one file, smoothed) updates the running statistics, then is
    z-scored with them; returned in the model's input space."""
    norm = RunningNorm(model.x_mu, model.x_sd.astype(np.float64) ** 2, n0)
    out = np.zeros(X.shape, dtype=np.float32)
    for t in range(X.shape[0]):
        norm.update(X[t])
        out[t] = to_model_input(norm.zscore(X[t]), model)
    return out


# ------------------------------------------------------------------ arm (c)

class FineTunedGRU(GRUDecoder):
    """A GRUDecoder trained from a base model's weights instead of a fresh network (warm start). fit() is
    GRUDecoder.fit unchanged: inputs and targets are z-scored with the new training bins' statistics
    (the day's calibration data), and early stopping uses the new validation bins."""
    name = "GRU fine-tuned"

    def __init__(self, base, base_key, lr, seed, max_epochs=FT_MAX_EPOCHS, patience=FT_PATIENCE):
        super().__init__(hidden=base.hidden, n_layers=base.n_layers, dropout=base.dropout, lr=lr,
                         weight_decay=base.weight_decay, chunk=base.chunk, burn_in=base.burn_in,
                         batch=base.batch, max_epochs=max_epochs, patience=patience, unit_dropout=0.0,
                         seed=seed)
        self.base_key = base_key
        self._base_state = copy.deepcopy(base.net.state_dict())

    def params(self):
        out = super().params()
        out["warm_start_from"] = self.base_key
        return out

    def _build_net(self, n_in):
        net = super()._build_net(n_in)
        net.load_state_dict(self._base_state)
        return net

    def fit(self, X, y, train, val, excluded=None):
        super().fit(X, y, train, val, excluded)
        del self._base_state          # the trained weights are in self.net; no second copy in the cache
        return self


# ------------------------------------------------------------------ scoring

def r2_vw(y_true, y_pred):
    """FALCON's metric: sklearn r2_score with multioutput='variance_weighted'."""
    from sklearn.metrics import r2_score
    return float(r2_score(y_true, y_pred, multioutput="variance_weighted"))


def day_r2(pairs):
    """Pooled variance-weighted R² of one day: pairs of (y_true, y_pred), eval-mask bins only."""
    ys, ps = [], []
    for y_true, y_pred in pairs:
        ys.append(y_true)
        ps.append(y_pred)
    return r2_vw(np.concatenate(ys), np.concatenate(ps))


# ------------------------------------------------------------------ selection

def select(score, grid, larger, smaller):
    """
    Spec rule: the value with the best score; a tie within TIE_MARGIN goes to the smaller value. Then frozen
    rule 10 at the edges: if the choice is the largest (smallest) value scored, the next larger (smaller)
    value is scored, and taken only if it gains at least RULE10_GAIN over the choice; repeated while it does.
    score: value -> float. larger / smaller: value -> the next value outward. Returns (choice, scores).
    """
    scores = {}
    for value in grid:
        scores[value] = score(value)
    best_score = max(scores.values())
    choice = None
    for value in sorted(scores):
        if choice is None and scores[value] >= best_score - TIE_MARGIN:
            choice = value
    for direction in ("up", "down"):
        while True:
            if direction == "up":
                if choice != max(scores):
                    break
                nxt = larger(choice)
            else:
                if choice != min(scores):
                    break
                nxt = smaller(choice)
            if nxt is None:
                break
            if nxt not in scores:
                scores[nxt] = score(nxt)
            if scores[nxt] < scores[choice] + RULE10_GAIN:
                break
            choice = nxt
    return choice, scores


def larger_size(size):
    return size * 2


def smaller_size(size):
    if size // 2 < 8:
        return None
    return size // 2


LR_LADDER = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def larger_lr(lr):
    index = LR_LADDER.index(lr)
    if index + 1 >= len(LR_LADDER):
        return None
    return LR_LADDER[index + 1]


def smaller_lr(lr):
    index = LR_LADDER.index(lr)
    if index == 0:
        return None
    return LR_LADDER[index - 1]


# ------------------------------------------------------------------ bootstrap (secondary)

def block_stats(y_true, y_pred, block):
    """Sufficient statistics of consecutive `block`-bin blocks: per block and output, the count, sum y,
    sum y² and sum of squared error. Returns an array [n_blocks, 4, 2]."""
    n = len(y_true)
    starts = list(range(0, n, block))
    out = np.zeros((len(starts), 4, 2), dtype=np.float64)
    for i, s in enumerate(starts):
        yt = y_true[s:s + block].astype(np.float64)
        yp = y_pred[s:s + block].astype(np.float64)
        out[i, 0] = len(yt)
        out[i, 1] = yt.sum(0)
        out[i, 2] = (yt ** 2).sum(0)
        out[i, 3] = ((yt - yp) ** 2).sum(0)
    return out


def r2_from_stats(stats):
    """Variance-weighted R² (1 - total SSE / total SST) from summed block statistics [4, 2]."""
    count = stats[0]
    sst = stats[2] - stats[1] ** 2 / count
    return float(1.0 - stats[3].sum() / sst.sum())


# ------------------------------------------------------------------ arm (d) ladder (spec falcon-m2-v3)
LADDER_GAIN = 0.01             # a piece stays only if it gains at least this much ...
N0_GRID = [250, 1250, None]    # ... seeded normalization; None = no update (static day statistics)
N0_LESS_ADAPTATION = [None, 1250, 250]   # tie order: less adaptation first
ENSEMBLE_SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def day_stats(records, keep):
    """Per-channel mean and SD of one day's smoothed inputs over its records' eval-mask bins."""
    parts = []
    for rec in records:
        parts.append(rec["X"][rec["eval_mask"]][:, keep])
    X = np.concatenate(parts).astype(np.float64)
    return X.mean(0), X.std(0)


def per_day_zscored(rec, keep, mu, sd):
    """A copy of a record whose inputs are its kept channels z-scored with a day's statistics (SD below
    SD_FLOOR: centred only). The copy's X has len(keep) columns; downstream code uses all of them."""
    out = dict(rec)
    safe = np.where(sd < SD_FLOOR, 1.0, sd)
    out["X"] = ((rec["X"][:, keep] - mu) / safe).astype(np.float32)
    return out


def keep_piece(gain, ci_low, threshold=LADDER_GAIN):
    """The ladder's rule: a piece stays iff it gains >= 0.01 and the paired-bootstrap lower bound is > 0."""
    return gain >= threshold and ci_low > 0


def choose_n0(scores, margin=TIE_MARGIN):
    """scores: {n0: mean R²} over N0_GRID (None = no update). The best; a tie within `margin` goes to less
    adaptation (None, then 1250, then 250)."""
    best = None
    for n0 in scores:
        if best is None or scores[n0] > scores[best]:
            best = n0
    for n0 in N0_LESS_ADAPTATION:
        if n0 in scores and scores[n0] >= scores[best] - margin:
            return n0
    return best


def state_r2_from_stats(stat_sets, counts):
    """A state's score for one bootstrap draw. stat_sets: list over prediction sets (one per seed, or the one
    ensemble) of {day: block stats [n_blocks, 4, 2]}; counts: {day: block weights}. Each set's mean over days
    of the day R², then the mean over sets."""
    per_set = []
    for stats in stat_sets:
        per_day = []
        for day in sorted(stats):
            summed = np.tensordot(counts[day], stats[day], axes=(0, 0))
            per_day.append(r2_from_stats(summed))
        per_set.append(np.mean(per_day))
    return float(np.mean(per_set))
