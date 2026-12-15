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
sha256sum "$provider/backends/kl1/v04/provider.h" "$src"/{owner.cpp,owner.h,images.csv,test_owner.cpp}
for side in a b; do
    mkdir "$side"
    "$cxx" "${flags[@]}" -O3 -fPIC -c "$src/owner.cpp" -o "$side/owner.o"
    ar rcsD "$side/libw8stream_owner.a" "$side/owner.o"
done
cmp a/libw8stream_owner.a b/libw8stream_owner.a
cp a/libw8stream_owner.a .
sha256sum libw8stream_owner.a
nm --defined-only libw8stream_owner.a
for opt in 0 3; do
    "$cxx" "${flags[@]}" "-O$opt" -fsanitize=undefined -fno-sanitize-recover=all \
        "$src/owner.cpp" "$src/test_owner.cpp" -o "mock-$opt"
    "./mock-$opt"
done
