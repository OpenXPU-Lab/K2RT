#!/usr/bin/env sh
set -eu

if [ "$#" -ne 4 ]; then
    echo 'usage: sh build.sh XRE_INCLUDE XRE_ELF RUST_LIBK2RT_SO OUTPUT_DIRECTORY' >&2
    exit 2
fi
code=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
include=$(realpath "$1")
sdk=$(realpath "$2")
rust=$(realpath "$3")
mkdir -p "$4"
out=$(realpath "$4")
if [ -e "$out/libk2rt-v04-native.so" ] || [ -e "$out/libk2rt.so" ] || [ -e "$out/libxpurt.so.1" ]; then
    echo 'choose a fresh output directory' >&2
    exit 2
fi

sh "$code/check-sdk.sh" "$include" "$sdk" "$out/abi"
readelf -d "$sdk" | grep -F 'Library soname: [libxpurt.so.1]'
cp "$rust" "$out/libk2rt.so"
cp "$sdk" "$out/libxpurt.so.1"
cc -shared -pthread "$out/abi/provider.o" "$out/abi/archived_owner.o" -L"$out" \
    -lk2rt -l:libxpurt.so.1 -l:libcrypto.so.3 -Wl,-z,defs -Wl,-z,now '-Wl,-rpath,$ORIGIN' \
    -Wl,--version-script,"$code/exports.map" -o "$out/libk2rt-v04-native.so"

cc --version
sha256sum "$sdk" "$rust" "$out/libk2rt.so" "$out/libxpurt.so.1" "$out/libk2rt-v04-native.so"
readelf -d "$out/libk2rt-v04-native.so"
nm -D --defined-only "$out/libk2rt-v04-native.so"
