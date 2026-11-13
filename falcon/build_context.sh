#!/bin/bash
# Assemble a small Docker build context for one FALCON M2 arm: build_context.sh ARM EXPORT_DIR OUT_DIR
# (the repo root holds the model cache and cannot be the context). Counts what it copies.
set -euo pipefail
ARM=$1; EXPORTS=$2; OUT=$3
REPO="$(cd "$(dirname "$0")/.." && pwd)"
FALCON=$HOME/falcon-challenge
rm -rf "$OUT"; mkdir -p "$OUT/falcon_pkg" "$OUT/experiments" "$OUT/falcon"
cp "$REPO/falcon/Dockerfile.m2" "$OUT/Dockerfile"
cp "$REPO/falcon/requirements-np1.txt" "$OUT/requirements.txt"
cp -R "$REPO/decoders" "$OUT/decoders"; rm -rf "$OUT/decoders/__pycache__"
cp "$REPO/experiments/falcon_m2_lib.py" "$OUT/experiments/"
cp "$REPO/falcon/decode_m2.py" "$REPO/falcon/export_m2.py" "$REPO/falcon/run_m2.py" "$OUT/falcon/"
cp "$FALCON/setup.py" "$FALCON/pyproject.toml" "$FALCON/README.md" "$OUT/falcon_pkg/"
cp -R "$FALCON/falcon_challenge" "$OUT/falcon_pkg/falcon_challenge"; find "$OUT/falcon_pkg" -name __pycache__ -type d -prune -exec rm -rf {} +
cp -R "$EXPORTS" "$OUT/exports"
n=$(find "$OUT/exports" -type f | wc -l | tr -d ' ')
m=$(python3 -c "import json,sys; print(len(json.load(open('$OUT/exports/manifest.json'))['files']) + 1)")
if [ "$n" != "$m" ] || [ "$n" = "0" ]; then echo "exports: $n files, manifest lists $m" >&2; exit 1; fi
echo "context for arm $ARM at $OUT: $n export files"
