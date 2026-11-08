"""Print what's inside one NWB session: arrays, units, trials, behavior."""
import sys
import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

path = sys.argv[1] if len(sys.argv) > 1 else \
    "data/sub-M/sub-M_ses-CO-20140203_behavior+ecephys.nwb"

with NWBHDF5IO(path, "r") as io:
    nwb = io.read()
    print("=" * 70)
    print("SESSION:", nwb.session_description, "|", nwb.session_start_time)

    print("\n--- ELECTRODE GROUPS (arrays) ---")
    for name, g in nwb.electrode_groups.items():
        print(f"{name}: location={g.location} | {g.description}")

    print("\n--- ELECTRODES TABLE ---")
    elec = nwb.electrodes.to_dataframe()
    print("columns:", list(elec.columns), "| rows:", len(elec))
    print(elec.head(5))

    print("\n--- UNITS ---")
    units = nwb.units
    print("columns:", units.colnames, "| n units:", len(units))
    st = units["spike_times"][0]
    print(f"unit 0: {len(st)} spikes, first at {st[0]:.3f}s, last at {st[-1]:.3f}s")

    print("\n--- TRIALS ---")
    trials = nwb.trials.to_dataframe()
    print("columns:", list(trials.columns), "| n trials:", len(trials))
    print(trials.head(5))

    print("\n--- PROCESSING MODULES (behavior lives here) ---")
    for mname, mod in nwb.processing.items():
        for iname, iface in mod.data_interfaces.items():
            print(f"{mname}/{iname}  [{type(iface).__name__}]")
            children = getattr(iface, "spatial_series", None) or getattr(iface, "time_series", None)
            series = children.items() if children else [(iname, iface)]
            for sname, s in series:
                if hasattr(s, "data"):
                    if getattr(s, "rate", None):
                        rate = f"{s.rate} Hz"
                    elif getattr(s, "timestamps", None) is not None:
                        rate = f"~{1 / np.median(np.diff(s.timestamps[:1000])):.1f} Hz (timestamps)"
                    else:
                        rate = "?"
                    print(f"    {sname}: shape={s.data.shape}, unit={getattr(s, 'unit', '')}, rate={rate}")

    print("\n--- ACQUISITION ---")
    for k, v in nwb.acquisition.items():
        print(k, type(v).__name__, getattr(getattr(v, "data", None), "shape", ""))
