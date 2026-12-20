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
CORE=$(arduino-cli core list 2>/dev/null | awk '$1 == "arduino:zephyr" { print $2 }')
# The core compiles sketches with -std=gnu++17; this comes later on the line, so
# C++20 wins. -O2 is the core's own optimization level for sketches.
# The workloads' shared headers (workloads/eskf/eskf.hpp), as <eskf/eskf.hpp>.
WORKLOADS=$(cd "$HERE/../../workloads" && pwd)
FLAGS="-std=gnu++20 -I$MTL5/include -I$GEN -I$WORKLOADS"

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
