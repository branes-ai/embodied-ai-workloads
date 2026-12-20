#!/usr/bin/env bash
# Build the eaw_mcu firmware for the Arduino Ventuno Q's STM32H5F5 (issue 79), on
# the Ventuno's Linux side, with Arduino's Zephyr core and arduino-cli.
#
#   MTL5=~/mtl5 firmware/eaw_mcu/build.sh
#
# MTL5 is an MTL5 tree with include/ and the CMake-generated mtl/version.hpp in
# generated/ or build/include/ (a configured checkout has the latter). Its commit
# is read with git, or taken from MTL5_COMMIT for a tree that is not a checkout.
# The binary and build_info.json (the flags, the MTL5 commit, the core's version)
# go to firmware/eaw_mcu/build/; eaw_mcu_run.py puts the latter in each result.
#
# The msckf's start states are made first, on the host (host/msckf_snapshots.cpp,
# with the host's c++, CXX to override), for the sizes in MSCKF_SIZES
# (window:features), into build/gen/msckf_snapshots.hpp: the MCU has no room for
# the filter that makes them, and refuses a size without one.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${MTL5:?set MTL5 to an MTL5 tree}"
MTL5=$(cd "$MTL5" && pwd)
FQBN=arduino:zephyr:ventunoq:link_mode=static,wait_linux_boot=no

GEN=""
for d in "$MTL5/generated" "$MTL5/build/include"; do
    if [ -f "$d/mtl/version.hpp" ]; then GEN=$d; break; fi
done
[ -n "$GEN" ] || { echo "no mtl/version.hpp under $MTL5/generated or $MTL5/build/include" >&2; exit 1; }

COMMIT=${MTL5_COMMIT:-$(git -C "$MTL5" rev-parse HEAD 2>/dev/null || echo unknown)}
# The ISR stage's size (100 features, a window of 10) and the host sweep's around
# it that can fit in the MCU's RAM in some format (about 200 KB of flash).
MSCKF_SIZES=${MSCKF_SIZES:-"10:25 10:50 10:100 10:200 5:100"}
CORE=$(arduino-cli core list 2>/dev/null | awk '$1 == "arduino:zephyr" { print $2 }')
# The core compiles sketches with -std=gnu++17; this comes later on the line, so
# C++20 wins. -O2 is the core's own optimization level for sketches.
# The workloads' shared headers (workloads/eskf/eskf.hpp), as <eskf/eskf.hpp>.
WORKLOADS=$(cd "$HERE/../../workloads" && pwd)
mkdir -p "$HERE/build/gen"
${CXX:-c++} -std=c++20 -O2 -I"$MTL5/include" -I"$GEN" -I"$WORKLOADS" \
    "$HERE/host/msckf_snapshots.cpp" -o "$HERE/build/gen/msckf_snapshots"
# shellcheck disable=SC2086  # MSCKF_SIZES is a list
"$HERE/build/gen/msckf_snapshots" $MSCKF_SIZES > "$HERE/build/gen/msckf_snapshots.hpp.new"
mv "$HERE/build/gen/msckf_snapshots.hpp.new" "$HERE/build/gen/msckf_snapshots.hpp"
FLAGS="-std=gnu++20 -I$MTL5/include -I$GEN -I$WORKLOADS -I$HERE/build/gen"

arduino-cli compile -b "$FQBN" --build-property "compiler.cpp.extra_flags=$FLAGS" \
    --output-dir "$HERE/build" "$HERE"
python3 - "$HERE/build/build_info.json" "$COMMIT" "${CORE:-unknown}" "$FLAGS" <<'PY'
import json, sys
path, commit, core, flags = sys.argv[1:]
flags = " ".join(f for f in flags.split() if not f.startswith("-I"))   # no local paths
with open(path, "w") as f:
    json.dump({"mtl5": commit, "core": core,
               "flags": "arduino:zephyr %s, %s, -fno-exceptions -fno-rtti" % (core, flags)}, f)
    f.write("\n")
PY
echo "built $HERE/build (MTL5 $COMMIT, core ${CORE:-unknown})"
