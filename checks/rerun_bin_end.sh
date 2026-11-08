#!/bin/bash
# Unattended reruns on bin-end labels (decision log 2026-11-08): Experiment A at its
# selected settings, then random and structured channel loss. After each run:
#   - stop if the script failed;
#   - stop if the H1 or H2 verdict differs from the bin-center verdict (H1 supported,
#     H2 not supported) — a changed verdict is written up, not continued past;
#   - commit the run's outputs (the next run's clean-tree guard needs a clean tree);
#   - rerun the full test suite (frozen rule 12: models were added to the cache); stop on
#     any failure.
# Logs go to scratch/rerun_bin_end/. Usage: caffeinate -i bash checks/rerun_bin_end.sh
set -u
cd "$(dirname "$0")/.."
LOGS=scratch/rerun_bin_end
mkdir -p "$LOGS"
PYTHON=.venv/bin/python
TRAILER="Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"

stop() {
    echo "STOPPED at $(date +%H:%M:%S): $1" | tee -a "$LOGS/driver.log"
    exit 1
}

suite() {
    echo "suite after $1 ($(date +%H:%M:%S))" >> "$LOGS/driver.log"
    if ! $PYTHON -m pytest tests/ -q -p no:cacheprovider > "$LOGS/suite_after_$1.log" 2>&1; then
        stop "test suite failed after $1 (see $LOGS/suite_after_$1.log)"
    fi
    tail -1 "$LOGS/suite_after_$1.log" >> "$LOGS/driver.log"
}

step() {
    # step <name> <script> <outputs to commit...>
    local name=$1 script=$2
    shift 2
    echo "start $name ($(date +%H:%M:%S)) at $(git rev-parse --short HEAD)" >> "$LOGS/driver.log"
    if ! $PYTHON -u "$script" > "$LOGS/$name.log" 2>&1; then
        stop "$name exited with an error (see $LOGS/$name.log)"
    fi
    echo "done $name ($(date +%H:%M:%S))" >> "$LOGS/driver.log"
}

commit_outputs() {
    # commit_outputs <name> <message> <paths...>
    local name=$1 message=$2
    shift 2
    git add "$@" || stop "git add failed for $name"
    git commit -q -m "$message" -m "$TRAILER" || stop "commit failed for $name"
    echo "committed $name: $(git rev-parse --short HEAD)" >> "$LOGS/driver.log"
}

# 1. Experiment A, seeds 1-5 (trains the 10 plain deep models).
step baselines experiments/baselines_fixed_config.py
commit_outputs baselines "Experiment A on bin-end labels, seeds 1-5 (fixed settings)" results.csv
suite baselines

# 2. Random channel loss (trains the 10 dropout models; reuses the plain ones).
step channel_loss_random experiments/channel_loss_random.py
grep -q "H1 verdict (vs Kalman; zeroed, 50% loss, kept fraction): supported (" "$LOGS/channel_loss_random.log" \
    || stop "H1 verdict changed (see $LOGS/channel_loss_random.log)"
commit_outputs channel_loss_random "Random channel loss on bin-end labels, seeds 1-5: H1 verdict unchanged (supported)" \
    results.csv results/channel_loss_random_draws.csv results/channel_loss_random_h1.csv figures/channel_loss_random.png
suite channel_loss_random

# 3. Structured channel loss (all models cached).
step channel_loss_structured experiments/channel_loss_structured.py
grep -q "H2 verdict (zeroed, control same_array): not supported (" "$LOGS/channel_loss_structured.log" \
    || stop "H2 verdict changed (see $LOGS/channel_loss_structured.log)"
commit_outputs channel_loss_structured "Structured channel loss on bin-end labels, seeds 1-5: H2 verdict unchanged (not supported)" \
    results.csv results/channel_loss_structured_draws.csv results/channel_loss_structured_h2.csv figures/channel_loss_structured.png
suite channel_loss_structured

echo "ALL DONE at $(date +%H:%M:%S)" | tee -a "$LOGS/driver.log"
