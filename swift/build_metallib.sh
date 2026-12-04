#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SHADER_DIR="$SCRIPT_DIR/Sources/H2OLightningMetal/Shaders"
ABI_INCLUDE_DIR="$SCRIPT_DIR/Sources/CH2OMetalShaderABI/include"
PIPELINE_SWIFT="$SCRIPT_DIR/Sources/H2OLightningMetal/MetalPipelineLibrary.swift"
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
STAGE_LIB=""
STAGE_SHA=""
cleanup() {
  rm -rf "$TMP_DIR"
  if [ -n "$STAGE_LIB" ] && [ -e "$STAGE_LIB" ]; then
    rm -f "$STAGE_LIB"
  fi
  if [ -n "$STAGE_SHA" ] && [ -e "$STAGE_SHA" ]; then
    rm -f "$STAGE_SHA"
  fi
}
trap cleanup EXIT

mkdir -p "$OUT_DIR"

METAL_INCLUDES=()
if [ -d "$ABI_INCLUDE_DIR" ]; then
  METAL_INCLUDES+=("-I" "$ABI_INCLUDE_DIR")
fi

AIRS=()
for src in "$SHADER_DIR"/*.metal; do
  name="$(basename "$src" .metal)"
  air="$TMP_DIR/$name.air"
  echo "Compiling $name.metal (Metal 4.0 + MPP, macOS ${MIN_OS}+, -O3 -Wall -Wextra)..."
  xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min="$MIN_OS" -O3 -Wall -Wextra ${METAL_INCLUDES[@]+"${METAL_INCLUDES[@]}"} -c "$src" -o "$air"
  AIRS+=("$air")
done

TMP_LIB="$TMP_DIR/H2OLightningShaders.metallib"
OUT_LIB="$OUT_DIR/H2OLightningShaders.metallib"
OUT_SHA="$OUT_DIR/H2OLightningShaders.sha256"
xcrun -sdk macosx metallib "${AIRS[@]}" -o "$TMP_LIB"

if [ "$VERIFY_ARCHS" -eq 1 ]; then
  echo "=== Verifying metallib header (target macOS ${MIN_OS}, Metal 4.0) ==="
  HEADER_DUMP="$TMP_DIR/headers.txt"
  xcrun -sdk macosx metal-readobj --headers "$TMP_LIB" > "$HEADER_DUMP"
  grep -m 10 -E "Platform:|PlatformMajor|PlatformMinor|PlatformUpdate|MetalMajorVersion|MetalMinorVersion" "$HEADER_DUMP"

  python3 - "$HEADER_DUMP" "$TMP_LIB" "$PIPELINE_SWIFT" <<'PY'
import re
import subprocess
import sys
from pathlib import Path

header_text = Path(sys.argv[1]).read_text(encoding="utf-8")
metallib_path = sys.argv[2]
pipeline_swift = Path(sys.argv[3]).read_text(encoding="utf-8")

def require_field(pattern: str, expected: str, label: str) -> None:
    m = re.search(pattern, header_text)
    if not m:
        raise SystemExit(f"ERROR: missing {label} in metal-readobj --headers")
    got = m.group(1).strip()
    if got != expected:
        raise SystemExit(f"ERROR: {label} mismatch: got '{got}', expected '{expected}'")

require_field(r"Platform:\s*(.+)", "METALLIB_PLATFORM_MACOS (0x1)", "Platform")
require_field(r"PlatformMajor:\s*(\d+)", "26", "PlatformMajor")
require_field(r"PlatformMinor:\s*(\d+)", "2", "PlatformMinor")
require_field(r"PlatformUpdate:\s*(\d+)", "0", "PlatformUpdate")

metal_majors = re.findall(r"MetalMajorVersion:\s*(\d+)", header_text)
if not metal_majors or any(v != "4" for v in metal_majors):
    raise SystemExit(f"ERROR: expected all functions to have MetalMajorVersion=4, got {sorted(set(metal_majors))}")

nm_out = subprocess.check_output(["xcrun", "-sdk", "macosx", "metal-nm", metallib_path], text=True)
lib_symbols = set()
for line in nm_out.splitlines():
    parts = line.strip().split()
    if len(parts) >= 3 and parts[1] == "T":
        lib_symbols.add(parts[2])

expected_kernels = sorted(set(re.findall(r'makePSO\("([^"]+)"\)', pipeline_swift)))
if not expected_kernels:
    raise SystemExit("ERROR: found 0 makePSO(...) calls in MetalPipelineLibrary.swift")

missing = [k for k in expected_kernels if k not in lib_symbols]
if missing:
    raise SystemExit(f"ERROR: {len(missing)} kernel(s) missing from metallib: {missing}")

print(f"  [OK] Header verified (macOS 26.2, Metal 4.0) and all {len(expected_kernels)} Swift kernels present in metallib")
PY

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
      {"compute_function": "bicubic_horiz_pillow"},
      {"compute_function": "bicubic_vert_pack_pillow"}
    ]
  }
}
JSON
  for arch in applegpu_g13s applegpu_g14s applegpu_g15s applegpu_g16s applegpu_g17s; do
    xcrun -sdk macosx metal-tt -arch "$arch" -macos-version-min "$MIN_OS" "$TMP_LIB" "$TMP_DIR/non_mpp.mtlp-json" -o "$TMP_DIR/${arch}.bin"
    echo "  [OK] $arch (macOS ${MIN_OS}) -> $(stat -f%z "$TMP_DIR/${arch}.bin") bytes"
  done
  SDK_MAJOR="$(xcrun -sdk macosx --show-sdk-version | cut -d. -f1)"
  if [ "${SDK_MAJOR:-0}" -ge 27 ]; then
    xcrun -sdk macosx metal-tt -arch applegpu_g18g -macos-version-min 27.0 "$TMP_LIB" "$TMP_DIR/non_mpp.mtlp-json" -o "$TMP_DIR/applegpu_g18g.bin"
    echo "  [OK] applegpu_g18g (macOS 27.0) -> $(stat -f%z "$TMP_DIR/applegpu_g18g.bin") bytes"
  else
    echo "  [SKIP] applegpu_g18g (requires macOS 27.0+ SDK; active SDK major=${SDK_MAJOR:-unknown})"
  fi
fi

STAGE_LIB="$OUT_DIR/.H2OLightningShaders.metallib.$$.tmp"
cp "$TMP_LIB" "$STAGE_LIB"
mv -f "$STAGE_LIB" "$OUT_LIB"
STAGE_LIB=""

STAGE_SHA="$OUT_DIR/.H2OLightningShaders.sha256.$$.tmp"
python3 - "$SCRIPT_DIR" "$STAGE_SHA" <<'PY'
import hashlib
import sys
from pathlib import Path

swift_root = Path(sys.argv[1])
out_sha = Path(sys.argv[2])

tracked = sorted((swift_root / "Sources/H2OLightningMetal/Shaders").glob("*.metal"))
abi_header = swift_root / "Sources/CH2OMetalShaderABI/include/H2OMetalShaderABI.h"
if abi_header.is_file():
    tracked.append(abi_header)
tracked.append(swift_root / "Sources/H2OLightningMetal/Resources/H2OLightningShaders.metallib")

entries = []
for p in tracked:
    rel = p.relative_to(swift_root).as_posix()
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    entries.append((rel, digest))
entries.sort(key=lambda item: item[0])

out_sha.write_text("\n".join(f"{digest}  {rel}" for rel, digest in entries) + "\n", encoding="utf-8")
PY
mv -f "$STAGE_SHA" "$OUT_SHA"
STAGE_SHA=""

ls -lh "$OUT_LIB" "$OUT_SHA"
