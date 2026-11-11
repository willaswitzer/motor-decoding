"""Item 28 (random-target sessions): does the raw NWB trial table record target positions?
(Willa, 2026-11-11: "use recorded target positions if the trial table has them".)

`data.py` drops the `target_corners` column when it loads a session, so the item 28 draft's first
check (on the loaded table) could not see it. This check reads the raw trial table of each monkey M
random-target file read-only and records, per session: the columns, the shape and an example of
every array-valued column, the distinct values of target_id, target_dir and target_size over all
trials (NaN excluded), the behaviour interfaces in the file, whether `target_corners` varies within and across trials, and how its
entries line up with each trial's reaches (`num_targets`, go cues). Nothing is loaded through data.py.

Usage:  python checks/rt_target_fields.py      # writes checks/rt_target_fields.json
"""
import json
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "sub-M"
OUT = REPO / "checks" / "rt_target_fields.json"


def describe(value):
    array = np.asarray(value)
    out = {"dtype": str(array.dtype), "shape": list(array.shape)}
    if array.dtype.kind in "fiu" and array.size > 0:
        out["min"] = float(np.nanmin(array))
        out["max"] = float(np.nanmax(array))
        out["n_nan"] = int(np.isnan(array).sum()) if array.dtype.kind == "f" else 0
    return out


def session_report(path):
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        trials = nwb.trials.to_dataframe()
        columns = {}
        for name in trials.columns:
            first = trials[name].iloc[0]
            if np.ndim(first) > 0:
                columns[name] = {"array_valued": True, "first_trial": describe(first)}
            else:
                columns[name] = {"array_valued": False, "n_unique": int(trials[name].nunique()),
                                 "example": str(first)}
        interfaces = {}
        for module_name, module in nwb.processing.items():
            for name, interface in module.data_interfaces.items():
                series = getattr(interface, "time_series", None) or getattr(interface, "spatial_series", None)
                interfaces[f"{module_name}/{name}"] = sorted(series) if series else type(interface).__name__
        values = {}
        for name in ["target_id", "target_dir", "target_size"]:
            if name in trials:
                flat = np.concatenate([np.atleast_1d(np.asarray(v, float)) for v in trials[name]])
                values[name] = sorted(float(v) for v in np.unique(flat[np.isfinite(flat)]))
        report = {"file": path.name, "n_trials": int(len(trials)),
                  "processing_interfaces": interfaces, "distinct_values_over_all_trials": values,
                  "n_rewarded": int((trials.result == "R").sum()) if "result" in trials else None,
                  "columns": columns}
        if "target_corners" in trials:
            rewarded = trials[trials.result == "R"]
            shapes, n_targets, n_go, distinct = [], [], [], []
            for _, row in rewarded.iterrows():
                corners = np.asarray(row.target_corners, float)
                shapes.append(list(corners.shape))
                n_targets.append(int(row.num_targets) if "num_targets" in row else None)
                go = np.atleast_1d(np.asarray(row.go_cue_time_array, float)) if "go_cue_time_array" in row else []
                n_go.append(int(np.sum(np.isfinite(go))))
                distinct.append(corners.round(3).tobytes())
            first = np.asarray(rewarded.target_corners.iloc[0], float)
            report["target_corners"] = {
                "shapes_seen": sorted({tuple(s) for s in shapes}),
                "num_targets_seen": sorted({n for n in n_targets if n is not None}),
                "finite_go_cues_seen": sorted(set(n_go)),
                "n_distinct_across_rewarded_trials": len(set(distinct)),
                "first_rewarded_trial": first.round(3).tolist(),
            }
        return report


def main():
    reports = []
    for path in sorted(DATA.glob("*_ses-RT-*_behavior+ecephys.nwb")):
        reports.append(session_report(path))
        r = reports[-1]
        tc = r.get("target_corners")
        print(f"{r['file']}: {r['n_trials']} trials ({r['n_rewarded']} rewarded); "
              f"target_corners {'absent' if tc is None else tc['shapes_seen']}", flush=True)
    co = sorted(DATA.glob("*_ses-CO-20140203_behavior+ecephys.nwb"))
    out = {"rt_sessions": reports, "co_day0_for_comparison": session_report(co[0]) if co else None}
    OUT.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(f"-> {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
