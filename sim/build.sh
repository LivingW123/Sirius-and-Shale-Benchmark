#!/bin/bash
# Build both simulators. Requires g++ (C++20) and make; no boost/tbb needed
# (the Shale tree carries shim headers replacing the boost subset it used).
# On Windows, run under WSL.
set -e
cd "$(dirname "$0")"

echo "== Shale =="
make -C shale-simulator
echo "== htsim core (Opera fork) =="
make -C opera-sim/src/opera libhtsim.a -j"$(nproc)" 2>/dev/null || \
    make -C opera-sim/src/opera -j"$(nproc)" || true
test -f opera-sim/src/opera/libhtsim.a
echo "== Sirius module =="
make -C opera-sim/src/sirius

echo
echo "binaries:"
echo "  $(pwd)/shale-simulator/sim"
echo "  $(pwd)/opera-sim/src/sirius/htsim_sirius"
