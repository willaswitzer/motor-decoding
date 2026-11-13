"""Image entry point for FALCON M2 arms (a)-(d) (spec falcon-m2-v2/v3). Loads the arm's export (never a pickle)
and runs the official evaluator on the phase given.

    python falcon/run_m2.py --arm a|b|c|d --exports DIR --evaluation local|remote --phase minival|test
"""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["a", "b", "c", "d"], required=True)
    ap.add_argument("--exports", required=True)
    ap.add_argument("--evaluation", choices=["local", "remote"], required=True)
    ap.add_argument("--phase", choices=["minival", "test"], required=True)
    a = ap.parse_args()
    from falcon_challenge.evaluator import FalconEvaluator
    decoder = decoder_for(a.arm, a.exports)
    print(f"arm {a.arm}: decoder ready ({type(decoder).__name__})", flush=True)
    FalconEvaluator(eval_remote=a.evaluation == "remote", split="m2", dataloader_workers=0).evaluate(decoder, phase=a.phase)


if __name__ == "__main__":
    main()
