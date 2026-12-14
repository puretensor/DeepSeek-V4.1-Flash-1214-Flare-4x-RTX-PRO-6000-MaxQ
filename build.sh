#!/usr/bin/env bash
# Clone NVIDIA/hyperflare-inference at pinned commit 2b4676dafdd9d8b50c1fecf5287e5089c901dc6d (or v0.7.4),
# apply PureTensor's opt-in compatibility patch, and build the release flare binary.
# Requires Rust/cargo and protoc on PATH (or PROTOC=/path/to/protoc).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
REF="${FLARE_REF:-2b4676dafdd9d8b50c1fecf5287e5089c901dc6d}"
SRC="${FLARE_SRC_DIR:-$ROOT/build/hyperflare-inference}"
OUT="${FLARE_BIN_OUT:-$ROOT/build/flare}"

mkdir -p "$(dirname "$SRC")"
if [ ! -d "$SRC/.git" ]; then
  git clone https://github.com/NVIDIA/hyperflare-inference.git "$SRC"
else
  git -C "$SRC" fetch origin --tags
fi
git -C "$SRC" checkout --force "$REF"
git -C "$SRC" reset --hard "$REF"

PATCH="$ROOT/patches/flare-main-20261214.patch"
if [ "$REF" = "v0.7.4" ]; then
  PATCH="$ROOT/patches/flare-v0.7.4.patch"
fi
git -C "$SRC" apply "$PATCH"
cargo build --locked --release --manifest-path "$SRC/flare-cli/Cargo.toml" --bin flare
cp -a "$SRC/flare-cli/target/release/flare" "$OUT"
chmod 755 "$OUT"
echo "Built: $OUT"
sha256sum "$OUT"
