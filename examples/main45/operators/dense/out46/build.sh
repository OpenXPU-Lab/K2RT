#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
provider=$(realpath "${1:?provider17 source root}")
common=$(realpath "${2:?dense41 include directory}")
out=$(realpath -m "${3:?new output directory}")
src=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir "$out"
cd "$out"
flags=(-std=c++17 -Wall -Wextra -Werror -I"$provider/include" -I"$provider/backends/kl1/v04" -I"$common")
g++ --version | head -1
manifest=$(sed -n 's/^#define K2RT46_OUT_MANIFEST "\([0-9a-f]*\)"$/\1/p' "$src/owner.h")
printf '%s  %s\n' "$manifest" "$src/images.csv" | sha256sum -c -
sha256sum "$provider/backends/kl1/v04/provider.h" "$common"/{dense41.h,k2rt41_op.h} \
    "$src"/{owner.cpp,owner.h,test_owner.cpp}
for side in a b; do
    mkdir "$side"
    g++ "${flags[@]}" -O3 -fPIC -c "$src/owner.cpp" -o "$side/owner.o"
    ar rcsD "$side/libout46_owner.a" "$side/owner.o"
done
cmp a/libout46_owner.a b/libout46_owner.a
cp a/libout46_owner.a .
sha256sum libout46_owner.a
nm --defined-only libout46_owner.a
if nm -u libout46_owner.a | grep -Eq 'k2rt_v04_(wait|upload|download|copy|alloc|bind|close)'; then
    echo 'Unexpected synchronous or resource-owning provider dependency'
    exit 1
fi
for opt in 0 3; do
    g++ "${flags[@]}" "-O$opt" -fsanitize=undefined -fno-sanitize-recover=all \
        "$src/owner.cpp" "$src/test_owner.cpp" -o "mock-$opt"
    "./mock-$opt"
done
