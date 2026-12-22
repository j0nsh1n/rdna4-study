#!/bin/sh
# Build flipclient into the folder given as the first argument
# (default: ../../build/flipclient relative to this script).
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
BUILD=${1:-$SCRIPT_DIR/../../build/flipclient}
mkdir -p "$BUILD"

WAYLAND_CLIENT_CFLAGS=$(pkg-config --cflags wayland-client)

PROTOCOLS=$(pkg-config --variable=pkgdatadir wayland-protocols 2>/dev/null || true)
if [ -z "$PROTOCOLS" ]; then
    PROTOCOLS=/usr/share/wayland-protocols
fi
XDG_SHELL=$PROTOCOLS/stable/xdg-shell/xdg-shell.xml
PRESENTATION_TIME=$PROTOCOLS/stable/presentation-time/presentation-time.xml

wayland-scanner client-header "$XDG_SHELL" "$BUILD/xdg-shell-client-protocol.h"
wayland-scanner private-code "$XDG_SHELL" "$BUILD/xdg-shell-protocol.c"
wayland-scanner client-header "$PRESENTATION_TIME" "$BUILD/presentation-time-client-protocol.h"
wayland-scanner private-code "$PRESENTATION_TIME" "$BUILD/presentation-time-protocol.c"

CC=${CC:-cc}

# Generated protocol code is compiled separately without warnings promoted to errors;
# flipclient.c itself is compiled with -Werror.
$CC -std=c17 -O2 -w -I"$BUILD" $WAYLAND_CLIENT_CFLAGS -c "$BUILD/xdg-shell-protocol.c" -o "$BUILD/xdg-shell-protocol.o"
$CC -std=c17 -O2 -w -I"$BUILD" $WAYLAND_CLIENT_CFLAGS -c "$BUILD/presentation-time-protocol.c" -o "$BUILD/presentation-time-protocol.o"
$CC -std=c17 -Wall -Wextra -Werror -O2 -D_POSIX_C_SOURCE=200809L -I"$BUILD" \
    "$SCRIPT_DIR/flipclient.c" \
    "$BUILD/xdg-shell-protocol.o" "$BUILD/presentation-time-protocol.o" \
    $(pkg-config --cflags --libs vulkan wayland-client) \
    -lm -o "$BUILD/flipclient"
