#!/usr/bin/env sh
set -eu

if [ "$#" -ne 2 ]; then
    echo 'usage: sh build.sh DIRECTORY_CONTAINING_PLAN_INC PRIVATE_PROVIDER_ROOT' >&2
    exit 2
fi

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
llama="$here/../llama"
plan=$(realpath "$1")
private=$(realpath "$2")
header="$private/source/backends/kl1/v04"
lib="$private/lib"
test -f "$plan/plan.inc"
test -f "$llama/k2rt41-cache.h"
test -f "$lib/libk2rt-v04-native17.so"
test ! -e "$lib/libk2rt41.so"
test ! -L "$lib/libk2rt41.so"
tmp=$(mktemp -d "$lib/.main41-build.XXXXXX")
trap 'rm -f "$tmp/libk2rt41.so"; rmdir "$tmp"' EXIT HUP INT TERM
unset LD_PRELOAD LD_LIBRARY_PATH
"${CXX:-c++}" -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -shared -pthread \
    -I"$plan" -I"$header" -I"$private/source/include" -I"$llama" \
    "$here/src/resident.cpp" "$here/src/dispatch.cpp" "$here/src/pack.cpp" \
    -L"$lib" -l:libk2rt-v04-native17.so -ldl -Wl,-z,defs -Wl,-z,now '-Wl,-rpath,$ORIGIN' \
    -o "$tmp/libk2rt41.so"
readelf -d "$tmp/libk2rt41.so" | grep -F 'Shared library: [libk2rt-v04-native17.so]'
readelf -V "$tmp/libk2rt41.so" | grep -F 'K2RT_Q414_1.0'
ln "$tmp/libk2rt41.so" "$lib/libk2rt41.so"
sha256sum "$lib/libk2rt41.so"
