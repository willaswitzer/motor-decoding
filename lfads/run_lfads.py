"""Train one lfads-torch model with our configs (lfads/configs). RUNS IN .venv-lfads, not the
main environment. Spec: docs/specs/experiment-b-dynamics-v1.md, B3.

Usage:  .venv-lfads/bin/python lfads/run_lfads.py <dataset: lorenz | day0> <seed> [max_epochs]
Outputs go to scratch/lfads_runs/<dataset>_seed<seed>/ (lfads_output_<file>.h5 holds the
posterior-mean factors per split; csv_logs/ holds the per-epoch train/valid losses).
"""
import os
import shutil
import sys
from pathlib import Path

import lfads_torch.run_model as run_model_module

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / "lfads" / "configs" / "single.yaml"


def main():
    dataset, seed = sys.argv[1], int(sys.argv[2])
    run_dir = REPO / "scratch" / "lfads_runs" / f"{dataset}_seed{seed}"
    if run_dir.exists():
        shutil.rmtree(run_dir)                 # only ever this script's own run directory
    run_dir.mkdir(parents=True)
    # Hydra needs the config path relative to lfads_torch/run_model.py.
    relative = os.path.relpath(CONFIG, Path(run_model_module.__file__).parent)
    overrides = {"model": dataset, "datamodule": dataset, "seed": seed}
    if len(sys.argv) > 3:
        overrides["trainer.max_epochs"] = int(sys.argv[3])
    # the datamodule configs read the data path from MOTOR_DECODING_ROOT (no hard-coded home path)
    os.environ.setdefault("MOTOR_DECODING_ROOT", str(REPO))
    os.chdir(run_dir)
    run_model_module.run_model(overrides=overrides, config_path=relative)
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
