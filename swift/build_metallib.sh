#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SHADER_DIR="$SCRIPT_DIR/Sources/H2OLightningMetal/Shaders"
OUT_DIR="$SCRIPT_DIR/Sources/H2OLightningMetal/Resources"
MIN_OS="26.2"
VERIFY_ARCHS=0

for arg in "$@"; do
  case "$arg" in
    --verify-archs) VERIFY_ARCHS=1 ;;
    *) echo "Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

mkdir -p "$OUT_DIR"

AIRS=()
for src in "$SHADER_DIR"/*.metal; do
  name="$(basename "$src" .metal)"
  air="$TMP_DIR/$name.air"
  echo "Compiling $name.metal (Metal 4.0 + MPP, macOS ${MIN_OS}+, -O3)..."
  xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min="$MIN_OS" -O3 -c "$src" -o "$air"
  AIRS+=("$air")
done

OUT_LIB="$OUT_DIR/H2OLightningShaders.metallib"
xcrun -sdk macosx metallib "${AIRS[@]}" -o "$OUT_LIB"
ls -lh "$OUT_LIB"

if [ "$VERIFY_ARCHS" -eq 1 ]; then
  echo "=== Verifying metallib header (target macOS ${MIN_OS}) ==="
  xcrun -sdk macosx metal-readobj --headers "$OUT_LIB" | grep -E "PlatformMajor|PlatformMinor|PlatformUpdate|MetalMajorVersion|MetalMinorVersion" | head -n 10

  echo "=== Verifying offline native translation across M1..M6 GPUs (non-MPP kernels) ==="
  cat > "$TMP_DIR/non_mpp.mtlp-json" <<'JSON'
{
  "pipelines": {
    "compute_pipelines": [
      {"compute_function": "qmv_int8_g32"},
      {"compute_function": "qmv_uint4_g32"},
      {"compute_function": "qmv_swiglu_int8_g32"},
      {"compute_function": "qmv_swiglu_uint4_g32"},
      {"compute_function": "qmv_fp16"},
      {"compute_function": "gdn_conv1d_silu"},
      {"compute_function": "gdn_update_conv_state"},
      {"compute_function": "gdn_l2norm_and_gates"},
      {"compute_function": "gdn_chunk_wy_prepare"},
      {"compute_function": "gdn_chunk_recurrence"},
      {"compute_function": "gdn_step_decode"},
      {"compute_function": "gdn_gated_rmsnorm"},
      {"compute_function": "attn_qknorm_mrope_scatter"},
      {"compute_function": "flash_attn_decode_gqa"},
      {"compute_function": "flash_attn_decode_splitk_part"},
      {"compute_function": "flash_attn_decode_splitk_reduce"},
      {"compute_function": "vit_qkv_rope_split"},
      {"compute_function": "embed_int8_scatter"},
      {"compute_function": "fused_add_rmsnorm"},
      {"compute_function": "vit_add_bilinear_pos_embed"},
      {"compute_function": "vit_layernorm_fp32_to_fp16"},
      {"compute_function": "cast_fp32_to_fp16"},
      {"compute_function": "bicubic_horiz_pillow"},
      {"compute_function": "bicubic_vert_pack_pillow"}
    ]
  }
}
JSON
  for arch in applegpu_g13s applegpu_g14s applegpu_g15s applegpu_g16s applegpu_g17s applegpu_g18g; do
    xcrun -sdk macosx metal-tt -arch "$arch" -macos-version-min 27.0 "$OUT_LIB" "$TMP_DIR/non_mpp.mtlp-json" -o "$TMP_DIR/${arch}.bin"
    echo "  [OK] $arch -> $(stat -f%z "$TMP_DIR/${arch}.bin") bytes"
  done
fi
