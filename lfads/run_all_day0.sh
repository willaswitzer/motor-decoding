#!/bin/bash
# B3: train LFADS on day 0 (spec docs/specs/experiment-b-dynamics-v1.md): seeds 0-5 on all
# 100 units (seed 0 = validation check only, rule 9), seeds 1-5 without duplicates (rule 13).
# Runs in .venv-lfads. Usage: bash lfads/run_all_day0.sh
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python lfads/make_day0.py
for seed in 0 1 2 3 4 5; do .venv-lfads/bin/python lfads/run_lfads.py day0 "$seed"; done
for seed in 1 2 3 4 5; do .venv-lfads/bin/python lfads/run_lfads.py day0dedup "$seed"; done
.venv/bin/python lfads/decode_day0.py
