#!/bin/bash
# Build one FALCON M2 arm's three targets back to back from one context (spec falcon-m2-v4), then check them:
#   falcon/build_arm.sh ARM EXPORT_DIR CONTEXT_DIR TAG RECORD_JSON
# Tags: falcon-m2-ARM:TAG (stage arm), falcon-m2-ARM:TAG-minival, falcon-m2-ARM:TAG-test.
set -euo pipefail
ARM=$1; EXPORTS=$2; CTX=$3; TAG=$4; RECORD=$5
REPO="$(cd "$(dirname "$0")/.." && pwd)"
"$REPO/falcon/build_context.sh" "$ARM" "$EXPORTS" "$CTX"
for TARGET in arm minival test; do
  NAME="falcon-m2-$ARM:$TAG"
  if [ "$TARGET" != "arm" ]; then NAME="$NAME-$TARGET"; fi
  docker buildx build --platform linux/amd64 --load --build-arg ARM="$ARM" --target "$TARGET" -t "$NAME" "$CTX"
done
python3 "$REPO/falcon/check_phase_tags.py" "falcon-m2-$ARM:$TAG" "falcon-m2-$ARM:$TAG-minival" \
  "falcon-m2-$ARM:$TAG-test" --arm "$ARM" --out "$RECORD"
