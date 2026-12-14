#!/usr/bin/env bash
# Download PureTensor's signed TP=4 gb202 Flare core for DeepSeek-V4.1-Flash-1214.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
FLARE_BIN="${FLARE_BIN:-$ROOT/build/flare}"
CORE_CACHE="${CORE_CACHE:-$ROOT/cores}"
HF_CACHE="${HF_CACHE:-$ROOT/hf-cache}"
REPO="${FLARE_REPO:-PureTensorAI/DeepSeek-V4.1-Flash-1214-FLARE}"
REV="${FLARE_REV:-gb202}"

[ -x "$FLARE_BIN" ] || { echo "Missing $FLARE_BIN (run ./build.sh or set FLARE_BIN)" >&2; exit 1; }
mkdir -p "$CORE_CACHE" "$HF_CACHE"
export HF_HUB_ENABLE_HF_TRANSFER=1

exec "$FLARE_BIN" download "$REPO" \
  --revision "$REV" \
  --filename model.safetensors \
  --tensor-parallel 4 \
  --publisher-keys "$ROOT/publisher.json" \
  --core-cache "$CORE_CACHE" \
  --cache-dir "$HF_CACHE"
