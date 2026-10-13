#!/usr/bin/env bash
#
# Build the Ricoh Theta X streaming path: libuvc-theta + gstthetauvc.
#
# WHY THIS EXISTS. `stream_server.py:theta_loop` shells out to a gst pipeline
# whose source element is `thetauvcsrc`. That element is not in any distro
# package — it comes from gstthetauvc, which links a Theta-specific FORK of
# libuvc. Both were built by hand on the lab G1 and the recipe was never
# captured, so the GR00T Thor had `theta-install/` missing entirely and the
# pipeline died as <defunct> with the server happily bound to :5561 publishing
# nothing. This script is that missing recipe.
#
# The Theta X does NOT expose a V4L2 node (`/dev/video*` stays empty) — it
# speaks a vendor UVC variant, which is the whole reason the forked libuvc is
# needed. There is no "just use v4l2src" shortcut.
#
# LAYOUT. Install artifacts must match what stream_server.py expects (:234-237):
#     thirdparty/theta-install/lib   libuvc-theta   -> LD_LIBRARY_PATH
#     thirdparty/gst-plugins         the plugin .so -> GST_PLUGIN_PATH
# Those are two DIFFERENT directories. Installing the plugin next to the
# library looks tidy and silently fails to load. `thirdparty/` is gitignored,
# so build output never reaches the repo.
#
# CHECKOUTS go OUTSIDE that tree, to $CAPRA_HOME/build/theta-src/, for two reasons:
# `backends/g1_real/` is rsync'd from the Mac on every `just groot-sync`, so two
# full git checkouts sitting in it would be dragged through every sync; and it
# keeps our sources next to the other things we build on this robot instead of
# scattering them. Override with THETA_SRC if you want them elsewhere.
#
# PREREQUISITE (needs sudo, so it is not done here):
#     sudo apt-get install -y libusb-1.0-0-dev
# Everything else — cmake, gcc, gstreamer 1.24 dev, nvv4l2decoder, nvjpegenc —
# is already on JetPack 7.
#
#   bash install_theta.sh [--clean]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THIRD="$HERE/thirdparty"
PREFIX="$THIRD/theta-install"
PLUGDIR="$THIRD/gst-plugins"
SRC="${THETA_SRC:-${CAPRA_HOME:-/home/unitree/capra}/build/theta-src}"

[ "${1:-}" = "--clean" ] && rm -rf "$PREFIX" "$PLUGDIR" "$SRC"
mkdir -p "$PREFIX" "$PLUGDIR" "$SRC"

pkg-config --exists libusb-1.0 || {
    echo "libusb-1.0 dev headers missing. Run:"
    echo "    sudo apt-get install -y libusb-1.0-0-dev"
    exit 2; }

# ── 1. libuvc-theta ─────────────────────────────────────────────────────────
# Ricoh's fork. Stock libuvc rejects the Theta's non-standard descriptors.
if [ ! -d "$SRC/libuvc-theta" ]; then
    git clone --depth 1 https://github.com/ricohapi/libuvc-theta.git "$SRC/libuvc-theta"
fi
cmake -S "$SRC/libuvc-theta" -B "$SRC/libuvc-theta/build" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON >/dev/null
cmake --build "$SRC/libuvc-theta/build" -j"$(nproc)" >/dev/null
cmake --install "$SRC/libuvc-theta/build" >/dev/null
echo "  libuvc-theta -> $PREFIX/lib"

# ── 2. gstthetauvc ──────────────────────────────────────────────────────────
if [ ! -d "$SRC/gstthetauvc" ]; then
    git clone --depth 1 https://github.com/nickel110/gstthetauvc.git "$SRC/gstthetauvc"
fi

# NO THETA X PATCH IS NEEDED, despite "patched for Theta X" in
# stream_server.py:223. Upstream does not match on product ID at all — it
# matches the USB product STRING by prefix (thetauvc.c:68,97):
#
#     static const char iProduct[] = "RICOH THETA";
#     strncmp(desc->product, iProduct, strlen(iProduct)) == 0
#
# Our device reports "RICOH THETA X", which has that prefix, so it is picked up
# unmodified. (An earlier version of this script patched in a 0x2717 case,
# reasoning from a PID table that does not exist. It anchored on a line that was
# never there and failed loudly, which is the only reason the mistake did not
# ship as a silently useless sed.)
#
# Verified only for LIVE mode; a device in still mode reports a different
# product string and is skipped, which is correct — it cannot stream either way.
TU="$SRC/gstthetauvc/thetauvc/thetauvc.c"
if grep -q 'iProduct\[\] = "RICOH THETA"' "$TU" 2>/dev/null; then
    echo "  device match: product-string prefix \"RICOH THETA\" — X is covered"
else
    echo "  NOTE: upstream's device-matching changed; verify it still accepts"
    echo "        a product string of \"RICOH THETA X\" before trusting a silent build."
fi

# The Makefile emits ONE plugin, gstthetauvc.so, holding both the src element
# and the optional transform filter — not the per-element libgst<name>.so that
# GStreamer convention would suggest. Globbing beats guessing the name.
MK="$SRC/gstthetauvc/thetauvc"
PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig:${PKG_CONFIG_PATH:-}" \
CFLAGS="-I$PREFIX/include" LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib" \
    make -C "$MK" -j"$(nproc)" >/dev/null
found=$(find "$MK" -maxdepth 1 -name "*.so" | head -1)
[ -n "$found" ] || { echo "  no plugin .so produced by make"; exit 1; }
cp "$found" "$PLUGDIR/"
echo "  $(basename "$found") -> $PLUGDIR"

# ── 3. Prove it loads ───────────────────────────────────────────────────────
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
