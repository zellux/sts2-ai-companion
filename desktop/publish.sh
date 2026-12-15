#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_PROJ="$ROOT_DIR/desktop/STS2Companion.App/STS2Companion.App.csproj"
OUT_BASE="$ROOT_DIR/desktop/publish"

RIDS=("$@")
if [ ${#RIDS[@]} -eq 0 ]; then
  RIDS=("osx-arm64" "win-x64")
fi

for RID in "${RIDS[@]}"; do
  OUT_DIR="$OUT_BASE/$RID"
  echo "=== Publishing STS2Companion ($RID) -> $OUT_DIR ==="
  dotnet publish "$APP_PROJ" \
    -c Release \
    -r "$RID" \
    --self-contained true \
    -p:PublishSingleFile=false \
    -p:DebugType=None \
    -p:DebugSymbols=false \
    -o "$OUT_DIR"
  echo "Published $RID ($(du -sh "$OUT_DIR" | awk '{print $1}'))"
done
