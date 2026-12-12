#!/usr/bin/env sh
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: sh build.sh ARCHIVED_RUST_LIBK2RT_SO OUTPUT_DIRECTORY" >&2
    exit 2
fi
code=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
archive=$(realpath "$1")
mkdir -p "$2"
out=$(CDPATH= cd -- "$2" && pwd)
cp "$archive" "$out/libk2rt.so"
cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -shared \
    -I"$code/../../../include" "$code/plan.c" "$code/execute.c" \
    -pthread -l:libcrypto.so.3 -L"$out" -lk2rt -Wl,-z,defs '-Wl,-rpath,$ORIGIN' \
    -o "$out/libk2rt-v03-native.so"
cc --version
sha256sum "$archive" "$out/libk2rt.so" "$out/libk2rt-v03-native.so"
readelf -d "$out/libk2rt-v03-native.so"
nm -D --defined-only "$out/libk2rt-v03-native.so"
