#!/usr/bin/env bash
# Build the P1 exact-output harness from a given fp8.cu, using the same
# compiler and codegen flags llama.cpp used for fp8.cu (read from a
# compile_commands.json), then check that mul_mat_fp8_wmma<true> has the
# identical device instruction stream in the harness and the llama object.
# Usage: p1-build.sh FP8CU OUTBIN [--compile-commands JSON] [--llama-object OBJ]
#                                [--reorder] [--nanflip]
#   --reorder  reverse the K-block walk in the extracted RDNA4 branch (sensitivity control;
#              the ISA check is skipped for this build, since the kernel differs on purpose)
#   --nanflip  compile in the NaN sign flip (the harness --nanflip flag does the same at run time)
# Defaults: P1_COMPILE_COMMANDS or the b3-102 build's compile_commands.json; the llama
# object is the entry's output path unless --llama-object overrides it.
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "usage: $0 FP8CU OUTBIN [--compile-commands JSON] [--llama-object OBJ] [--reorder] [--nanflip]" >&2
    exit 2
fi
FP8CU=$1
OUTBIN=$2
shift 2
REORDER=0
NANFLIP=0
CC_JSON=${P1_COMPILE_COMMANDS:-$(cd "$(dirname "$0")/../.." && pwd)/build/ai-speed/llama-work-b3-102/compile_commands.json}
LLAMA_OBJ=""
while [ $# -gt 0 ]; do
    case $1 in
        --reorder) REORDER=1 ;;
        --nanflip) NANFLIP=1 ;;
        --compile-commands) shift; [ $# -gt 0 ] && CC_JSON=$1 ;;
        --llama-object) shift; [ $# -gt 0 ] && LLAMA_OBJ=$1 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
if [ ! -f "$CC_JSON" ]; then
    echo "p1-build: compile_commands.json not found: $CC_JSON (use --compile-commands)" >&2
    exit 1
fi

# Wait for memory headroom first: compiling is the only heavy step here.
tries=0
while :; do
    avail=$(free -g | awk '/^Mem:/ {print $7}')
    if [ "$avail" -ge 8 ] || [ -z "$avail" ]; then
        break
    fi
    tries=$((tries + 1))
    if [ "$tries" -gt 120 ]; then
        echo "p1-build: under 8 GB available after waiting; refusing to compile" >&2
        exit 1
    fi
    echo "p1-build: ${avail} GB available, waiting 15 s for headroom" >&2
    sleep 15
done

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
SRC="$ROOT/src/study/p1_fp8cmp/p1_fp8cmp.hip"
EXTRACT="$ROOT/src/study/p1_fp8cmp/extract.py"
ISA_CHECK="$ROOT/src/study/p1_fp8cmp/isa_check.py"
if [ -e "$ROOT/src/study/p1_fp8cmp/fp8_kernel.h" ]; then
    echo "p1-build: fp8_kernel.h next to the .hip would shadow the extracted copy; refusing to build" >&2
    exit 1
fi

OUTDIR=$(dirname "$OUTBIN")
BUILD_DIR="$OUTDIR/$(basename "$OUTBIN").build"
mkdir -p "$BUILD_DIR"

# Compiler, offload arch, llama object path, then codegen flags: -O, -std,
# --offload-arch, -f/-m flags, --rocm-path/-isystem, and every -D from the
# llama line (a superset of the defines that touch device code).
FLAGFILE="$BUILD_DIR/codegen-flags.txt"
python3 - "$CC_JSON" > "$FLAGFILE" <<'PY'
import json, shlex, sys
with open(sys.argv[1]) as f:
    entries = json.load(f)
entry = next((e for e in entries if e.get("file", "").endswith("ggml-cuda/fp8.cu")), None)
if entry is None:
    sys.exit("no ggml-cuda/fp8.cu entry in compile_commands.json")
toks = shlex.split(entry["command"]) if "command" in entry else list(entry["arguments"])
compiler, flags, arch = toks[0], [], ""
i = 1
while i < len(toks):
    t = toks[i]
    if t in ("-o", "-c", "-x"):
        break
    if t == "-I":
        i += 2
        continue
    if t.startswith("--offload-arch="):
        arch = t.split("=", 1)[1]
        flags.append(t)
    elif t == "-isystem" and i + 1 < len(toks):
        flags.extend([t, toks[i + 1]])
        i += 1
    elif t.startswith(("-O", "-std=", "-f", "-m", "-D")) or t.startswith("--rocm-path"):
        flags.append(t)
    i += 1
print(compiler)
print(arch)
print(entry.get("output", ""))
print("\n".join(flags))
PY
COMPILER=$(sed -n '1p' "$FLAGFILE")
ARCH=$(sed -n '2p' "$FLAGFILE")
JSON_OBJ=$(sed -n '3p' "$FLAGFILE")
mapfile -t CODEGEN_FLAGS < <(sed -n '4,$p' "$FLAGFILE")
if [ -z "$ARCH" ]; then
    echo "p1-build: no --offload-arch in the compile line" >&2
    exit 1
fi
LLVM_BIN=$(dirname "$COMPILER")
ROCM_ROOT=$(dirname "$(dirname "$LLVM_BIN")")
HIPCC="$ROCM_ROOT/bin/hipcc"
if [ ! -x "$HIPCC" ]; then
    HIPCC=hipcc
fi
OBJDUMP="$LLVM_BIN/llvm-objdump"
if [ ! -x "$OBJDUMP" ]; then
    OBJDUMP=llvm-objdump
fi

extract_args=()
if [ "$REORDER" = 1 ]; then
    extract_args+=(--reorder)
fi
python3 "$EXTRACT" "$FP8CU" "$BUILD_DIR/fp8_kernel.h" "${extract_args[@]}"

nanflip_def=()
if [ "$NANFLIP" = 1 ]; then
    nanflip_def+=(-DP1_NANFLIP=1)
fi

# Same compiler and codegen flags as llama.cpp for the device code; hipcc
# only links the resulting object into the harness executable.
"$COMPILER" "${CODEGEN_FLAGS[@]}" -DHARNESS_ARCH="\"$ARCH\"" "${nanflip_def[@]}" \
    -Wall -Wextra -Werror -I"$BUILD_DIR" -x hip -c "$SRC" -o "$BUILD_DIR/harness.o"
"$HIPCC" --offload-arch="$ARCH" "$BUILD_DIR/harness.o" -o "$OUTBIN"

if [ -z "$LLAMA_OBJ" ]; then
    LLAMA_OBJ=$JSON_OBJ
fi
if [ "$REORDER" = 1 ]; then
    echo "p1-build: ISA check skipped (--reorder control build differs on purpose)" >&2
elif [ -z "$LLAMA_OBJ" ] || [ ! -f "$LLAMA_OBJ" ]; then
    echo "p1-build: no llama fp8 object to ISA-check against (use --llama-object): '$LLAMA_OBJ'" >&2
    exit 1
else
    python3 "$ISA_CHECK" "$OUTBIN" "$LLAMA_OBJ" --objdump "$OBJDUMP"
fi
echo "p1-build: built $OUTBIN"
