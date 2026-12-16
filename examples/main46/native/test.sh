#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: bash test.sh K2RT_ROOT' >&2; exit 2; }
root=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$tmp/provider"
python3 -IB "$here/stage.py" "$root" "$tmp/rows"
mkdir "$tmp/src"
sh "$root/examples/main43/native/stage_sources.sh" "$tmp/src"
cp "$root"/examples/main45/native/* "$tmp/src/"
cp "$tmp"/rows/* "$tmp/src/"
cd "$tmp/src"
python3 -IB "$here/integrate.py" .
lib="$root/native/kl1"
dense="$root/examples/main45/operators/dense"
packers=("$lib/native_weight.cpp" "$dense"/{w8k32,out46,w13ew}/pack.cpp "$dense/w13/affine.cpp"
         "$here"/../operators/{iq4,w5}/pack.cpp)
cc=${CC:-cc}
cxx=${CXX:-g++}
"$cc" -Wall -Wextra -Werror -std=c11 -fsyntax-only -x c rows46.h
for opt in 0 3; do
    "$cxx" -I"$root/examples" -I"$lib" -DK2RT_MOE44_GU=1 -std=c++17 -pthread -Wall -Wextra -Werror -O"$opt" \
        -fsanitize=undefined -fno-sanitize-recover=all -fno-fast-math -ffp-contract=off \
        -ffunction-sections -fdata-sections -Wl,--gc-sections \
        -I. -I"$root/include" -I"$tmp/provider/include" -I"$tmp/provider/backends/kl1/v04" \
        "$here/test_rows.cpp" moe45.cpp wsd43.cpp "${packers[@]}" -ldl -o "$tmp/test"
    "$tmp/test"
done
