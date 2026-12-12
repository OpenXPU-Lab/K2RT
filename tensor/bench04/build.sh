#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?new compiler output directory}
shift
mkdir -- "$out"
c++ -std=c++17 -O2 -Wall -Wextra -Werror "$here/bench.cpp" -o "$out/bench04-offline"
if (($#)); then
    include=${1:?XRE include directory}
    runtime=$(realpath "${2:?actual libxpurt.so}")
    c++ -std=c++17 -O2 -Wall -Wextra -Werror -DBENCH04_DEVICE -I"$include" \
        "$here/bench.cpp" "$runtime" -Wl,-rpath,"$(dirname "$runtime")" -ldl -o "$out/bench04"
    readelf -d "$out/bench04" > "$out/bench04.dynamic"
    sha256sum "$here/bench.cpp" "$include/xpu/runtime.h" "$include/xpu/defs.h" \
        "$runtime" "$out/bench04" > "$out/build.sha256"
fi
