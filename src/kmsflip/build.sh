#!/bin/sh
# Build kmsflip into the folder given as the first argument
# (default: ../../build/kmsflip relative to this script).
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
BUILD=${1:-$SCRIPT_DIR/../../build/kmsflip}
mkdir -p "$BUILD"

CC=${CC:-cc}

$CC -std=c17 -Wall -Wextra -Werror -O2 -D_POSIX_C_SOURCE=200809L \
    "$SCRIPT_DIR/kmsflip.c" \
    $(pkg-config --cflags --libs libdrm) \
    -o "$BUILD/kmsflip"
