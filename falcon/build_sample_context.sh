#!/bin/bash
# Build context for the sample ridge image (spec falcon-m2-v2, step 1): build_sample_context.sh MODEL_PKL OUT_DIR
# MODEL_PKL: the ridge refit under numpy 1.26.4 (its sha256 is printed and must be the one recorded).
set -euo pipefail
MODEL=$1; OUT=$2
REPO="$(cd "$(dirname "$0")/.." && pwd)"
FALCON=$HOME/falcon-challenge
rm -rf "$OUT"; mkdir -p "$OUT/falcon_pkg"
cp "$REPO/falcon/Dockerfile.sample-m2" "$OUT/Dockerfile"
cp "$REPO/falcon/requirements-np1.txt" "$OUT/requirements.txt"
cp "$MODEL" "$OUT/decoder.pkl"
cp -R "$FALCON/decoder_demos" "$OUT/decoder_demos"; rm -rf "$OUT/decoder_demos/__pycache__"
cp "$FALCON/setup.py" "$FALCON/pyproject.toml" "$FALCON/README.md" "$OUT/falcon_pkg/"
cp -R "$FALCON/falcon_challenge" "$OUT/falcon_pkg/falcon_challenge"; find "$OUT/falcon_pkg" -name __pycache__ -type d -prune -exec rm -rf {} +
echo "sample context at $OUT; model sha256 $(shasum -a 256 "$OUT/decoder.pkl" | cut -c1-12)"
