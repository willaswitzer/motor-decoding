"""Side check (2026-11-08): is GRU predict bit-reproducible in memory after training, and after save/reload? Day 0, bin-end labels, 1-epoch GRUs at hidden 16 and 256."""
import sys, tempfile, time
from pathlib import Path
import numpy as np, torch
sys.path[:0] = ["experiments", "."]
import channel_loss_random as experiment
from common import split_trials
from data import get_session, list_sessions
from decoders import active_units, causal_gaussian_smooth
from decoders.rnn import GRUDecoder
s = get_session(list_sessions().path[0])
train, val, test = split_trials(s["trial_ids"])
keep = active_units(s["spikes"], train, s["bin_size"], experiment.MIN_RATE_HZ)
X = causal_gaussian_smooth(s["spikes"][:, keep], 2.5)
print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, label_time {s['label_time']}")
for hidden in [16, 256]:
    started = time.time()
    fresh = GRUDecoder(hidden=hidden, max_epochs=1, seed=1).fit(X, s["velocity"], train, val)
    a, b = fresh.predict(X), fresh.predict(X)
    with tempfile.TemporaryDirectory() as d:
        torch.save(fresh, Path(d) / "m.pt"); loaded = torch.load(Path(d) / "m.pt", weights_only=False)
    c, e = loaded.predict(X), loaded.predict(X)
    fresh_again = fresh.predict(X)
    print(f"hidden {hidden} ({time.time() - started:.0f} s): fresh twice max diff {np.abs(a - b).max():.3g}; "
          f"loaded twice {np.abs(c - e).max():.3g}; loaded vs fresh {np.abs(a - c).max():.3g}; "
          f"fresh 3rd call vs 1st {np.abs(a - fresh_again).max():.3g}; weights equal {all(torch.equal(x, y) for x, y in zip(fresh.net.state_dict().values(), loaded.net.state_dict().values()))}")
