#!/usr/bin/env sh
# SPDX-License-Identifier: Apache-2.0
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
repo=$(realpath "$here/../../..")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
if [ "$#" -eq 0 ]; then
    python3 -IB "$here/provider17/stage.py" "$repo" "$tmp/source"
    headers="$tmp/source"
else
    test "$#" -eq 1
    headers=$(realpath "$1")
fi
for opt in 0 3; do
    "${CXX:-c++}" "-O$opt" -std=c++17 -Wall -Wextra -Werror -fsanitize=undefined \
        -I"$here/src" -I"$headers/backends/kl1/v04" -I"$headers/include" \
        "$here/tests/wsd_smoke42.cpp" -o "$tmp/wsd"
    "$tmp/wsd"
done
