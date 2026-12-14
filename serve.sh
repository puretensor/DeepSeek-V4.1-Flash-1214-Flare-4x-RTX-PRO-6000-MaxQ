#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 on 4x RTX PRO 6000 Blackwell Max-Q with NVIDIA Hyperflare (Flare).
# Usage:
#   CORE=/path/to/model.safetensors ./serve.sh prod   # production defaults (-13G VRAM headroom, stock clocks)
#   CORE=/path/to/model.safetensors ./serve.sh bench  # C=64 throughput tuning (alpha=0.35, checkpoint-extra=0)
set -euo pipefail

MODE="${1:-prod}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
FLARE_BIN="${FLARE_BIN:-$ROOT/build/flare}"
CORE="${CORE:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
SERVED="${SERVED_MODEL_NAME:-deepseek-v4.1-flash-1214}"
MEM_LIMIT="${FLARE_MEMORY_LIMIT:--13G}"
PUBLISHER_FP="8df015fa69db57a53f193dcdd230af31580979b412b4960ebe7c07e11ac76a59"

if [ -z "$CORE" ]; then
  CORE="$(find "$ROOT/cores" -name model.safetensors 2>/dev/null | head -n 1 || true)"
fi
[ -x "$FLARE_BIN" ] || { echo "Missing $FLARE_BIN (run ./build.sh or set FLARE_BIN)" >&2; exit 1; }
[ -f "$CORE" ] || { echo "Missing CORE model.safetensors (run ./download.sh or set CORE=/path/to/model.safetensors)" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
export FLARE_SPIKE_TEMPERATURE_RANGE="${FLARE_TEMPERATURE_RANGE:-0.01,2.0}"
export FLARE_SPIKE_DEFAULT_THINKING="${FLARE_DEFAULT_THINKING:-off}"
export FLARE_SPIKE_ANTHROPIC_VERSION_OPTIONAL="${FLARE_ANTHROPIC_VERSION_OPTIONAL:-1}"

EXTRA_ARGS=(--mtp-adaptive-verification-alpha 1.0)
if [ "$MODE" = "bench" ]; then
  EXTRA_ARGS=(--mtp-adaptive-verification-alpha 0.35 --scheduler-checkpoint-extra-work-fraction 0)
elif [ "$MODE" != "prod" ]; then
  echo "Usage: $0 [prod|bench]" >&2
  exit 2
fi

exec "$FLARE_BIN" run "$CORE" \
  --publisher-keys "$ROOT/publisher.json" \
  --dangerously-accept-publisher PureTensorAI \
  --dangerously-approve-key "$PUBLISHER_FP" \
  --gpus 0,1,2,3 \
  --max-concurrency 64 \
  --mtp-draft-tokens 7 \
  --mtp-adaptive-verification \
  --mtp-max-verification-token-budget 256 \
  --scheduler-policy balanced \
  --embedding-table-storage ram \
  --prefix-cache-memory 64G \
  --kv-cache-limit memory \
  "--memory-limit=$MEM_LIMIT" \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "$SERVED" \
  --no-advertise \
  "${EXTRA_ARGS[@]}"
