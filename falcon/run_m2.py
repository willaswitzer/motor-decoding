"""Image entry point for FALCON M2 arms (a)-(d) (spec falcon-m2-v2/v3). Loads the arm's export (never a pickle)
and runs the official evaluator on the phase given.

    python falcon/run_m2.py --arm a|b|c|d --exports DIR --evaluation local|remote --phase minival|test|auto

--phase auto (the images' default; Willa 2026-11-13): one image, identical bytes, for both EvalAI phases. The phase
is read from the mounted evaluation data, as FALCON's evaluator locates it (falcon_challenge 1.0.2,
get_eval_handles): <EVAL_DATA_PATH>/m2/eval present -> "test"; otherwise a minival folder -> "minival"; neither ->
error. The listing (folder and file names only) is printed, so each run's stdout records what it saw. A minival
run that succeeds shows the minival environment has no eval folder; the test phase needs eval/ (as every FALCON
test image does).
"""
import os
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_m2                            # noqa: E402  (sets up the repo paths)
import decode_m2                            # noqa: E402
import falcon_m2_lib as lib                 # noqa: E402


def decoder_for(arm, exports):
    cfg = lib.task_config()
    if arm == "d":
        return decode_m2.M2EnsembleDecoder(cfg, export_m2.load_plan(exports))
    models, tags = export_m2.load_exports(exports)
    if arm in ("a", "b"):
        return decode_m2.M2Decoder(cfg, arm, models["base"])
    day_models = {}
    for day in lib.HELD_OUT_DAYS:
        day_models[day] = models[f"day-{day}"]
    return decode_m2.M2Decoder(cfg, "c", models["base"], day_models, tags["held_in"], tags["held_out"])


def data_listing(data_root):
    """Folder and file names under <data_root>/m2 (two levels), for the log; no data are read."""
    lines = []
    base = Path(data_root) / "m2"
    if not base.exists():
        return [f"{base}: missing"]
    for sub in sorted(base.iterdir()):
        if sub.is_dir():
            names = []
            for f in sorted(sub.iterdir()):
                names.append(f.name)
            lines.append(f"{sub.name}/: {len(names)} entries {names}")
        else:
            lines.append(sub.name)
    return lines


def detect_phase(data_root):
    base = Path(data_root) / "m2"
    if (base / "eval").is_dir():
        return "test"
    if (base / "minival").is_dir():
        return "minival"
    for sub in sorted(base.glob("*minival")):
        if sub.is_dir():
            return "minival"
    raise SystemExit(f"--phase auto: neither {base}/eval nor a minival folder found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["a", "b", "c", "d"], required=True)
    ap.add_argument("--exports", required=True)
    ap.add_argument("--evaluation", choices=["local", "remote"], required=True)
    ap.add_argument("--phase", choices=["minival", "test", "auto"], required=True)
    a = ap.parse_args()
    from falcon_challenge.evaluator import FalconEvaluator
    decoder = decoder_for(a.arm, a.exports)
    print(f"arm {a.arm}: decoder ready ({type(decoder).__name__})", flush=True)
    data_root = os.environ.get("EVAL_DATA_PATH", "data")
    for line in data_listing(data_root):
        print(f"data: {line}", flush=True)
    phase = a.phase
    if phase == "auto":
        phase = detect_phase(data_root)
    print(f"phase: {phase} (requested {a.phase})", flush=True)
    FalconEvaluator(eval_remote=a.evaluation == "remote", split="m2", dataloader_workers=0).evaluate(decoder, phase=phase)


if __name__ == "__main__":
    main()
