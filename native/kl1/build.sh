#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 2 || $# = 3 ]] || { echo 'usage: build.sh K2RT_ROOT NEW_OUTPUT [MAIN46_EXAMPLES_PARENT]' >&2; exit 2; }
repo=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
examples="$repo/examples"
preview=$(realpath "${3:-$examples}")
mkdir -- "$2"
out=$(realpath "$2")
cxx=${CXX:-g++}
sources=(
    "$here/native_weight.cpp"
    "$examples/main43/native/src/wsd43.cpp"
    "$examples/main45/operators/dense/out46/pack.cpp"
    "$examples/main45/operators/dense/w13ew/pack.cpp"
    "$examples/main45/operators/dense/w13/affine.cpp"
    "$examples/main45/operators/dense/w8k32/pack.cpp"
    "$preview/main46/operators/iq4/pack.cpp"
    "$preview/main46/operators/w5/pack.cpp"
)
flags=(-std=c++17 -Wall -Wextra -Werror -I"$examples" -I"$preview")
for opt in 0 3; do
    "$cxx" "${flags[@]}" "-O$opt" -fsanitize=undefined -fno-sanitize-recover=all \
        "${sources[@]}" "$here/test_weight.cpp" -o "$out/test-weight-o$opt"
    "$out/test-weight-o$opt"
done
objects=()
for src in "${sources[@]}"; do
    object="$out/${#objects[@]}.o"
    "$cxx" "${flags[@]}" -O3 -fPIC -c "$src" -o "$object"
    objects+=("$object")
done
ar rcsD "$out/libk2rt-native-weight.a" "${objects[@]}"
