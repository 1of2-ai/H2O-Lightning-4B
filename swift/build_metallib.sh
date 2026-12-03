#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SHADER_DIR="$SCRIPT_DIR/Sources/H2OLightningMetal/Shaders"
OUT_DIR="$SCRIPT_DIR/Sources/H2OLightningMetal/Resources"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

mkdir -p "$OUT_DIR"

AIRS=()
for src in "$SHADER_DIR"/*.metal; do
  name="$(basename "$src" .metal)"
  air="$TMP_DIR/$name.air"
  echo "Compiling $name.metal (Metal 4.0 + MPP, -O3)..."
  xcrun -sdk macosx metal -std=metal4.0 -O3 -c "$src" -o "$air"
  AIRS+=("$air")
done

xcrun -sdk macosx metallib "${AIRS[@]}" -o "$OUT_DIR/H2OLightningShaders.metallib"
ls -lh "$OUT_DIR/H2OLightningShaders.metallib"
