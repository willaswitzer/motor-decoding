#!/bin/bash
# Fresh-clone test (backlog, Willa 2026-11-09): clean clone of HEAD + a new environment built
# only from requirements.lock, then regenerate one Experiment A number
# (checks/regenerate_wiener.py) and compare with the committed results.csv row.
# data/ is not in git: the clone reads the main repo's data/ through a read-only link.
# Writes checks/fresh_clone_test.json in the MAIN repo.
# Usage:  bash checks/fresh_clone_test.sh <empty work dir>
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$1"
mkdir -p "$WORK"
git clone -q "$REPO" "$WORK/clone"
cd "$WORK/clone"
HEAD_COMMIT="$(git rev-parse --short HEAD)"
ln -s "$REPO/data" data
uv venv -q --python 3.12.1 .venv
uv pip install -q --python .venv/bin/python -r requirements.lock
OUT="$(.venv/bin/python checks/regenerate_wiener.py 2>/dev/null | tail -1)"
.venv/bin/python - "$OUT" "$HEAD_COMMIT" "$REPO/checks/fresh_clone_test.json" <<'PY'
import json, sys, platform, subprocess
out = json.loads(sys.argv[1])
torch = subprocess.check_output([".venv/bin/python", "-c", "import torch, numpy; print(torch.__version__, numpy.__version__)"]).decode().split()
result = {"clone_of_commit": sys.argv[2], "python": platform.python_version(), "torch": torch[0], "numpy": torch[1],
          "environment": "uv venv + uv pip install -r requirements.lock (nothing else)", **out}
open(sys.argv[3], "w").write(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
PY
