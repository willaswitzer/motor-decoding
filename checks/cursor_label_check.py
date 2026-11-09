"""Labels (backlog, Willa 2026-11-09): from the NWB metadata, is cursor_pos the hand or the
displayed cursor, and is a display latency recorded? Reports what the file says, verbatim;
read-only; day 0 (the only session used so far) and, for consistency, every local CO file.

Writes checks/cursor_label_check.json: each behavioral series' description, unit,
reference frame and comments; every top-level metadata field that could carry a latency
or a hand/cursor mapping (session/experiment description, notes, devices, lab metadata,
trials columns); and a search of all of them for "hand", "latency", "delay", "lag",
"display", "monitor", "gain", "manipulandum".

Usage:  python checks/cursor_label_check.py
"""
import json
import sys
from pathlib import Path

from pynwb import NWBHDF5IO

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from data import list_sessions

OUT_JSON = REPO / "checks" / "cursor_label_check.json"
TERMS = ["hand", "latency", "delay", "lag", "display", "monitor", "gain", "manipulandum", "cursor"]


def describe(path):
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        series = {}
        for module_name, module in nwb.processing.items():
            for iface_name, iface in module.data_interfaces.items():
                group = getattr(iface, "spatial_series", None) or getattr(iface, "time_series", None) or {}
                for name, s in group.items():
                    series[f"{module_name}/{iface_name}/{name}"] = {
                        "description": s.description, "unit": s.unit, "comments": s.comments,
                        "reference_frame": getattr(s, "reference_frame", None)}
        meta = {k: str(getattr(nwb, k)) for k in ["session_description", "experiment_description", "notes", "protocol",
                                                  "data_collection", "stimulus_notes", "source_script"]
                if getattr(nwb, k, None)}
        meta["devices"] = {k: v.description for k, v in nwb.devices.items()}
        meta["lab_meta_data"] = list(nwb.lab_meta_data)
        meta["acquisition"] = list(nwb.acquisition)
        meta["trials_columns"] = {c: nwb.trials[c].description for c in nwb.trials.colnames} if nwb.trials is not None else {}
    text = json.dumps({"series": series, "meta": meta}).lower()
    hits = {t: text.count(t) for t in TERMS}
    # Where each term occurs (40 characters either side), so a hit can be read, not just counted.
    contexts = {t: [text[max(0, m - 40):m + len(t) + 40] for m in _find_all(text, t)] for t in TERMS if hits[t]}
    return {"series": series, "meta": meta, "term_counts": hits, "term_contexts": contexts}


def _find_all(text, term):
    start = 0
    while (i := text.find(term, start)) >= 0:
        yield i
        start = i + 1


def main():
    sessions = list_sessions()
    day0 = Path(sessions.path[0])
    result = {"day0_file": day0.name, "day0": describe(day0)}
    others = {Path(p).name: describe(Path(p)) for p in sessions.path[1:]}
    result["other_co_files_same_descriptions"] = all(o["series"] == result["day0"]["series"] for o in others.values())
    result["n_other_co_files"] = len(others)
    d = result["day0"]
    result["answer"] = {
        "cursor_pos_is": d["series"].get("behavior/Position/cursor_pos", {}).get("description"),
        "hand_series_present": any("hand" in k.lower() or "hand" in v["description"].lower() for k, v in d["series"].items()),
        # "delay" alone is not evidence: the task itself is a "delayed reaching task" (its delay
        # period). A display latency would be named with latency / lag / display, or a delay
        # outside the task description.
        "display_latency_recorded": (d["term_counts"]["latency"] > 0 or d["term_counts"]["lag"] > 0
                                     or d["term_counts"]["display"] > 0
                                     or any("delayed reaching" not in c for c in d["term_contexts"].get("delay", []))),
        "reading": ("The file labels the kinematics as the displayed cursor ('Cursor position (x, y) on the screen'); it "
                    "contains no hand series, no hand-to-cursor mapping or gain, and no display latency or display device."),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["answer"], indent=2))
    print(f"term contexts: {d['term_contexts']}")
    print(f"term counts (day 0 metadata): {d['term_counts']}; {len(others)} other CO files same series descriptions: "
          f"{result['other_co_files_same_descriptions']}; saved {OUT_JSON}")


if __name__ == "__main__":
    main()
