"""Verification rerun of a channel-loss experiment from the migrated model cache, with every
output (rows, draws, verdict CSV, figure) in scratch/verify/ instead of results.csv,
results/ and figures/. Usage: python checks/verify_run.py random|structured"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import common
from data import get_session, list_sessions

VERIFY_DIR = REPO / "scratch" / "verify"
which = sys.argv[1]
if which == "random":
    import channel_loss_random as experiment
    experiment.H1_CSV = VERIFY_DIR / "channel_loss_random_h1.csv"
    verdict_csv = experiment.H1_CSV
else:
    import channel_loss_structured as experiment
    experiment.H2_CSV = VERIFY_DIR / "channel_loss_structured_h2.csv"
    verdict_csv = experiment.H2_CSV
experiment.DRAWS_CSV = VERIFY_DIR / Path(experiment.DRAWS_CSV).name
experiment.FIGURES = VERIFY_DIR
common.RESULTS = VERIFY_DIR / f"{which}_rows.csv"
common.start_run([experiment.DRAWS_CSV, verdict_csv, common.RESULTS])
print(f"VERIFY RUN ({which}): every output goes to {VERIFY_DIR}")
experiment.run(get_session(list_sessions().path[0]))
