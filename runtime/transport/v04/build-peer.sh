#!/usr/bin/env sh
set -eu

if [ "$#" -ne 3 ]; then
    echo 'usage: sh build-peer.sh XRE_INCLUDE XRE_ELF OUTPUT_DIRECTORY' >&2
    exit 2
fi
code=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
include=$(realpath "$1")
sdk=$(realpath "$2")
mkdir -p "$3"
out=$(realpath "$3")
if [ -e "$out/libxpurt.so.1" ] || [ -e "$out/peer-case" ]; then
    echo 'choose a fresh output directory' >&2
    exit 2
fi
readelf -d "$sdk" | grep -F 'Library soname: [libxpurt.so.1]'
cp "$sdk" "$out/libxpurt.so.1"
cc -std=c11 -Wall -Wextra -Werror -O2 -I"$include" "$code/peer_case.c" \
    -L"$out" -l:libxpurt.so.1 -Wl,-z,now '-Wl,-rpath,$ORIGIN' -o "$out/peer-case"
sha256sum "$code/peer_case.c" "$include/xpu/defs.h" "$include/xpu/runtime.h" \
    "$sdk" "$out/libxpurt.so.1" "$out/peer-case"
readelf -d "$out/peer-case"
nm -D "$out/peer-case" | awk '$NF ~ /^xpu_/ {print}'
