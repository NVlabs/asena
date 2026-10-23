#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THIRD="$HERE/thirdparty"
PREFIX="$THIRD/theta-install"
PLUGDIR="$THIRD/gst-plugins"
SRC="${THETA_SRC:-${ASENA_HOME:-/home/unitree/asena}/build/theta-src}"

[ "${1:-}" = "--clean" ] && rm -rf "$PREFIX" "$PLUGDIR" "$SRC"
mkdir -p "$PREFIX" "$PLUGDIR" "$SRC"

pkg-config --exists libusb-1.0 || {
    echo "libusb-1.0 dev headers missing. Run:"
    echo "    sudo apt-get install -y libusb-1.0-0-dev"
    exit 2; }

if [ ! -d "$SRC/libuvc-theta" ]; then
    git clone --depth 1 https://github.com/ricohapi/libuvc-theta.git "$SRC/libuvc-theta"
fi
cmake -S "$SRC/libuvc-theta" -B "$SRC/libuvc-theta/build" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON >/dev/null
cmake --build "$SRC/libuvc-theta/build" -j"$(nproc)" >/dev/null
cmake --install "$SRC/libuvc-theta/build" >/dev/null
echo "  libuvc-theta -> $PREFIX/lib"

if [ ! -d "$SRC/gstthetauvc" ]; then
    git clone --depth 1 https://github.com/nickel110/gstthetauvc.git "$SRC/gstthetauvc"
fi

TU="$SRC/gstthetauvc/thetauvc/thetauvc.c"
if grep -q 'iProduct\[\] = "RICOH THETA"' "$TU" 2>/dev/null; then
    echo "  device match: product-string prefix \"RICOH THETA\" — X is covered"
else
    echo "  NOTE: upstream's device-matching changed; verify it still accepts"
    echo "        a product string of \"RICOH THETA X\" before trusting a silent build."
fi

MK="$SRC/gstthetauvc/thetauvc"
PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig:${PKG_CONFIG_PATH:-}" \
CFLAGS="-I$PREFIX/include" LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib" \
    make -C "$MK" -j"$(nproc)" >/dev/null
found=$(find "$MK" -maxdepth 1 -name "*.so" | head -1)
[ -n "$found" ] || { echo "  no plugin .so produced by make"; exit 1; }
cp "$found" "$PLUGDIR/"
echo "  $(basename "$found") -> $PLUGDIR"

export GST_PLUGIN_PATH="$PLUGDIR"
export LD_LIBRARY_PATH="$PREFIX/lib:${LD_LIBRARY_PATH:-}"
if gst-inspect-1.0 thetauvcsrc >/dev/null 2>&1; then
    echo "  OK  thetauvcsrc registers"
else
    echo "  FAIL thetauvcsrc does not register:"
    gst-inspect-1.0 thetauvcsrc 2>&1 | head -5
    exit 1
fi
echo
echo "Done. Start the stream with:  just groot-theta-server"
