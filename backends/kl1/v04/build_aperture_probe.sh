#!/usr/bin/env sh
set -eu

if [ "$#" -ne 4 ]; then
    echo 'usage: build_aperture_probe.sh XRE_INCLUDE XRE_ELF RUST_LIBK2RT_SO OUTPUT_DIRECTORY' >&2
    exit 2
fi
code=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
include=$(realpath "$1")
sdk=$(realpath "$2")
rust=$(realpath "$3")
mkdir "$4"
out=$(realpath "$4")
sh "$code/check-sdk.sh" "$include" "$sdk" "$out/abi"
cp "$rust" "$out/libk2rt.so"
cp "$sdk" "$out/libxpurt.so.1"
cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -pthread \
    -I"$include" -I"$code/../../../include" -c "$code/aperture_probe.c" -o "$out/abi/aperture_probe.o"
cc -shared -pthread "$out/abi/aperture_probe.o" "$out/abi/archived_owner.o" -L"$out" \
    -lk2rt -l:libxpurt.so.1 -l:libcrypto.so.3 -Wl,-z,defs -Wl,-z,now '-Wl,-rpath,$ORIGIN' \
    -Wl,--version-script,"$code/aperture_probe.map" -o "$out/libk2rt-v04-native.so"
nm -D --defined-only "$out/libk2rt-v04-native.so"
if nm -D --defined-only "$out/libk2rt-v04-native.so" | grep -E 'k2rt_v04_(launch|bind|validate_launch)'; then
    exit 1
fi
sha256sum "$out/libk2rt-v04-native.so" "$out/libxpurt.so.1" "$out/libk2rt.so"
