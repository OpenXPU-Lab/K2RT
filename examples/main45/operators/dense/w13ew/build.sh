#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "usage: bash build.sh PROVIDER17_SOURCE_ROOT NEW_OUT"
    exit 2
fi
provider=$(realpath "$1")
out=$(realpath -m "$2")
src=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir "$out"
cd "$out"
cxx=${CXX:-g++}
flags=(-std=c++17 -Wall -Wextra -Werror -I"$provider/include" -I"$provider/backends/kl1/v04")
"$cxx" --version | head -1
sha256sum "$provider/backends/kl1/v04/provider.h" "$src"/{owner.cpp,owner.h,images.csv,pack.h,pack.cpp,test_owner.cpp,test_pack.cpp}
for side in a b; do
    mkdir "$side"
    for pair in owner:"$src/owner.cpp" pack:"$src/pack.cpp" affine:"$src/../w13/affine.cpp"; do
        stem=${pair%%:*}
        inp=${pair#*:}
        "$cxx" "${flags[@]}" -O3 -fPIC -c "$inp" -o "$side/$stem.o"
    done
    ar rcsD "$side/libw13ew.a" "$side"/{owner,pack,affine}.o
done
cmp a/libw13ew.a b/libw13ew.a
cp a/libw13ew.a .
sha256sum libw13ew.a
for opt in 0 3; do
    "$cxx" "${flags[@]}" "-O$opt" -fsanitize=undefined -fno-sanitize-recover=all \
        "$src/owner.cpp" "$src/test_owner.cpp" -o "mock-owner-$opt"
    "./mock-owner-$opt"
    "$cxx" "${flags[@]}" "-O$opt" -fsanitize=undefined -fno-sanitize-recover=all \
        "$src/pack.cpp" "$src/../w13/affine.cpp" "$src/test_pack.cpp" -o "mock-pack-$opt"
    "./mock-pack-$opt"
done
