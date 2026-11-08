"""Item 31 measurement: Wiener test R² with velocity sampled at bin centers
(current data.py) vs at bin ends (no spikes after the labeled time)."""
import sys
from pathlib import Path
import numpy as np
from pynwb import NWBHDF5IO
REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "experiments"), str(REPO)]
from common import metrics, split_trials
from data import get_session, list_sessions
from decoders import WienerDecoder, active_units, causal_gaussian_smooth
import channel_loss_random as cl

path = list_sessions().path[0]
s = get_session(path)
bin_size = s["bin_size"]
centers = s["t"]
print("t is bin centers (spacing, first):", np.allclose(np.diff(centers), bin_size), centers[:2])
with NWBHDF5IO(str(path), "r") as io:
    nwb = io.read()
    vts = nwb.processing["behavior"]["Velocity"].time_series["cursor_vel"]
    vel_t = np.asarray(vts.timestamps[:]); vel = np.asarray(vts.data[:], dtype=np.float64)
ok = np.all(np.isfinite(vel), axis=1)
def sample(times):
    return np.stack([np.interp(times, vel_t[ok], vel[ok, k]) for k in range(2)], axis=1).astype(np.float32)
v_center = sample(centers); v_end = sample(centers + bin_size / 2)
print("center resample equals cached velocity:", np.array_equal(v_center, s["velocity"]))
print(f"raw velocity sample spacing: median {np.median(np.diff(vel_t))*1000:.1f} ms")

train, val, test = split_trials(s["trial_ids"])
keep = active_units(s["spikes"], train, bin_size, cl.MIN_RATE_HZ)
X = causal_gaussian_smooth(s["spikes"][:, keep], cl.SMOOTH_SD_BINS)
for name, v in [("bin centers (current)", v_center), ("bin ends (no future spikes)", v_end)]:
    m = WienerDecoder(**cl.CONFIG["Wiener"]).fit(X, v, train)
    for split_name, mask in [("val", val), ("test", test)]:
        r = metrics(v[mask], m.predict(X, rows=mask))
        print(f"Wiener, labels at {name:28s} {split_name}: R² {r['r2']:.4f} (x {r['r2_x']:.4f}, y {r['r2_y']:.4f})")
