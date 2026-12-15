#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$here/../..")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python3 -IB "$repo/examples/main41/native/provider17/stage.py" "$repo" "$tmp/provider"
mkdir "$tmp/src"
sh "$repo/examples/main43/native/stage_sources.sh" "$tmp/src"
cp "$here"/native/* "$tmp/src/"
(
    cd "$tmp/src"
    for flag in 0 1; do
        "${CXX:-c++}" -DK2RT_MOE44_GU=$flag -O3 -march=haswell -std=c++17 -pthread \
            -Werror -Wall -Wextra -I"$tmp/provider/include" -I"$repo/include" \
            -I"$tmp/provider/backends/kl1/v04" -fPIC -shared \
            resident.cpp dispatch.cpp pack.cpp adapter.cpp iq2s.cpp halfbound.cpp iq3xxs.cpp id18r.cpp wsd43.cpp \
            -o "$tmp/host-$flag.so"
        nm -D --defined-only "$tmp/host-$flag.so" | grep -E ' T k2rt44_head_v1$'
    done
)
python3 -B "$here/tests.py"
