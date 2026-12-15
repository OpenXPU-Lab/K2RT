#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 1 ]] || { echo 'usage: test.sh K2RT_ROOT' >&2; exit 2; }
repo=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cmp "$repo/include/k2rt41_op.h" "$here/k2rt41_op.h"
export CPLUS_INCLUDE_PATH="$repo/include"
python3 -IB "$repo/examples/main41/native/provider17/stage.py" "$repo" "$tmp/provider"
for name in w13ew w8stream; do
    bash "$here/$name/build.sh" "$tmp/provider" "$tmp/$name"
done
for name in w13q5 out46; do
    bash "$here/$name/build.sh" "$tmp/provider" "$here" "$tmp/$name"
done
cxx=${CXX:-g++}
for opt in 0 3; do
    "$cxx" -std=c++17 -Wall -Wextra -Werror "-O$opt" -fsanitize=undefined -fno-sanitize-recover=all \
        "$here/out46/pack.cpp" "$here/out46/test_pack.cpp" -o "$tmp/out46-pack"
    "$tmp/out46-pack"
    "$cxx" -std=c++17 -Wall -Wextra -Werror "-O$opt" -c "$here/w8k32/pack.cpp" -o "$tmp/w8-pack.o"
done
