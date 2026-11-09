"""Turn the Area2_Bump NWB file (DANDI 000127 version 0.220113.0359; Experiment C) into the
same arrays as data.py: spike counts [T, N], hand velocity and position [T, 2] at bin ENDS,
trial ids [T]. Mirrors data.py's conventions (20 ms bins, bin-end labels with the label time
in the cache name, rewarded trials only); experiments never touch the NWB file directly.

What differs from 000688 (recorded in the session dict):
  - the kinematics are the HAND (hand_pos, hand_vel: "Sampled at 1 kHz, low-pass filtered at
    100 Hz cutoff"), not a cursor;
  - the file holds several continuous segments of the session with gaps between them, so a
    bin is VALID only if every 1 kHz behaviour sample it covers, through its end, is finite;
    labels are never interpolated across a gap (invalid bins get NaN labels and trial id -1);
  - trials carry the active/passive structure: ctr_hold_bump (a passive bump during the centre
    hold), bump_dir, cond_dir (bump direction for passive trials, target direction for active
    ones), move_onset_time, and the Neural Latents Benchmark split ("train", "val", "test",
    "none"); only rewarded trials of the "train" and "val" splits are used (the "test" split's
    behaviour is withheld for the benchmark);
  - units have the benchmark's `heldout` flag (all units are loaded; the flag is kept).

    from area2_data import get_session, FILE
    s = get_session()          # cached after the first load

Run `python area2_data.py` for a summary.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO

ROOT = Path(__file__).parent
FILE = ROOT / "data" / "area2_bump" / "sub-Han" / "sub-Han_desc-train_behavior+ecephys.nwb"
CACHE_DIR = ROOT / "data" / "cache"
BIN = 0.02                      # seconds
LABEL_TIME = "bin_end"          # as data.py: kinematics sampled at each bin's end
USED_SPLITS = ("train", "val")
BEHAVIOUR_RATE = 1000.0         # Hz, hand_pos / hand_vel


def load_session(path=FILE, bin_size=BIN):
    """Read the NWB file and bin it. Slow; use get_session() to go through the cache."""
    path = Path(path)
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        behaviour = nwb.processing["behavior"]
        vel_series, pos_series = behaviour["hand_vel"], behaviour["hand_pos"]
        t_start = float(vel_series.starting_time)
        vel = np.asarray(vel_series.data[:], dtype=np.float64)
        pos = np.asarray(pos_series.data[:], dtype=np.float64)
        assert float(pos_series.starting_time) == t_start and len(pos) == len(vel)
        assert float(vel_series.rate) == BEHAVIOUR_RATE
        units = nwb.units
        spike_times = [np.asarray(units["spike_times"][i]) for i in range(len(units))]
        heldout = np.asarray(units["heldout"][:], dtype=bool)
        electrodes = nwb.electrodes.to_dataframe()
        first_electrode = [int(units["electrodes"][i].index[0]) for i in range(len(units))]
        unit_label = np.array([f"elec{e}" for e in first_electrode])
        unit_array = np.array([str(electrodes.loc[e, "group_name"]) for e in first_electrode])
        trials = nwb.trials.to_dataframe()

    sample_t = t_start + np.arange(len(vel)) / BEHAVIOUR_RATE
    # Edges on the 1 kHz sample grid: edge k is sample k * (bin_size * rate), exactly.
    step = int(round(bin_size * BEHAVIOUR_RATE))
    edges = sample_t[::step]
    centers = edges[:-1] + bin_size / 2
    label_times = edges[1:]

    # Validity: every behaviour sample from the bin's start through its end is finite.
    finite = np.all(np.isfinite(vel), axis=1) & np.all(np.isfinite(pos), axis=1)
    first = np.searchsorted(sample_t, edges[:-1], side="left")
    last = np.minimum(np.searchsorted(sample_t, label_times, side="right"), len(sample_t) - 1)
    bad_cumsum = np.concatenate([[0], np.cumsum(~finite)])
    valid = (bad_cumsum[last + 1] - bad_cumsum[first]) == 0

    ok = finite
    velocity = np.full((len(label_times), 2), np.nan, np.float32)
    position = np.full((len(label_times), 2), np.nan, np.float32)
    for k in range(2):
        velocity[valid, k] = np.interp(label_times[valid], sample_t[ok], vel[ok, k])
        position[valid, k] = np.interp(label_times[valid], sample_t[ok], pos[ok, k])

    # Spike times sit on a 1 ms grid that coincides with the bin edges (5% of spikes fall
    # exactly on an edge), so counting with floating-point edges would assign those spikes
    # arbitrarily. Count in integer milliseconds from the behaviour start instead: a spike at
    # ms index m belongs to bin m // MS_PER_BIN, so a spike exactly at a bin's end (its label
    # time) always goes to the NEXT bin: strict [start, end) causality.
    ms_per_bin = int(round(bin_size * 1000))
    n_bins = len(edges) - 1
    counts = []
    for st in spike_times:
        ms = (st - t_start) * 1000.0
        index = np.round(ms).astype(np.int64)
        assert np.abs(ms - index).max() < 1e-3, "spike times are not on the 1 ms grid"
        b = index // ms_per_bin
        b = b[(b >= 0) & (b < n_bins)]
        counts.append(np.bincount(b, minlength=n_bins))
    spikes = np.stack(counts, axis=1).astype(np.float32)

    trial_ids = np.full(len(centers), -1, dtype=np.int32)
    used = trials[(trials.result == "R") & trials.split.isin(USED_SPLITS)]
    for tid, r in used.iterrows():
        inside = (centers >= r.start_time) & (centers < r.stop_time) & valid
        trial_ids[inside] = tid

    return {
        "spikes": spikes,                  # [T, N] spike counts per bin, [start, end)
        "velocity": velocity,              # [T, 2] HAND velocity, cm/s, at bin ends (NaN if invalid)
        "position": position,              # [T, 2] HAND position, cm, at bin ends (NaN if invalid)
        "valid": valid,                    # [T] every behaviour sample in the bin is finite
        "trial_ids": trial_ids,            # [T] rewarded train/val trial id, -1 outside or invalid
        "t": centers.astype(np.float64),   # [T] bin centres, seconds
        "label_time": LABEL_TIME,
        "unit_array": unit_array,          # [N] electrode group
        "unit_label": unit_label,          # [N] electrode id
        "unit_heldout": heldout,           # [N] Neural Latents Benchmark held-out flag
        "trials": trials,                  # DataFrame, one row per trial
        "session": path.stem,
        "bin_size": bin_size,
        "kinematics": "hand",
    }


def get_session(path=FILE, bin_size=BIN, refresh=False):
    """Load from data/cache/ if present (the label time is in the name), else read and cache."""
    path = Path(path)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{path.stem}_bin{int(bin_size * 1000)}ms_{LABEL_TIME}"
    npz, pkl = CACHE_DIR / f"{tag}.npz", CACHE_DIR / f"{tag}_trials.pkl"
    if npz.exists() and pkl.exists() and not refresh:
        z = np.load(npz, allow_pickle=False)
        s = {k: z[k] for k in z.files}
        s["trials"] = pd.read_pickle(pkl)
        s.update(session=path.stem, bin_size=bin_size, label_time=LABEL_TIME, kinematics="hand")
        return s
    s = load_session(path, bin_size)
    np.savez_compressed(npz, **{k: v for k, v in s.items() if isinstance(v, np.ndarray)})
    s["trials"].to_pickle(pkl)
    return s


if __name__ == "__main__":
    s = get_session()
    T, N = s["spikes"].shape
    tr = s["trials"]
    used = tr[(tr.result == "R") & tr.split.isin(USED_SPLITS)]
    print(f"{s['session']}: {T} bins x {s['bin_size'] * 1000:.0f} ms ({s['valid'].mean():.2%} valid), {N} units "
          f"({s['unit_heldout'].sum()} benchmark-held-out)")
    print(f"  rewarded train/val trials: {len(used)} (passive bump during centre hold: {int(used.ctr_hold_bump.sum())}, "
          f"active: {int((~used.ctr_hold_bump.astype(bool)).sum())})")
    print(f"  bins in those trials: {(s['trial_ids'] >= 0).sum()}")
