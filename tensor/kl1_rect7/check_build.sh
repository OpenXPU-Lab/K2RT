#!/usr/bin/env bash
set -euo pipefail
cd /src
archive=$(realpath "$1")
out=$(realpath "$2")
temp=$(mktemp -d)
trap 'rm -r -- "$temp"' EXIT
prefix="${K2RT_SDK_ARCHIVE_PREFIX:?set K2RT_SDK_ARCHIVE_PREFIX}"/xre
tar -C "$temp" -xzf "$archive" "$prefix"
xre="$temp/$prefix"
echo "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $xre/so/libxpurt.so" | sha256sum -c -
ln -sf libxpurt.so "$xre/so/libxpurt.so.1"
for arm in a b; do
    g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -isystem "$xre/include" \
        tensor/kl1_rect7/device_check.cpp "$xre/so/libxpurt.so" -ldl -o "$temp/rect-check-$arm"
done
cmp "$temp/rect-check-a" "$temp/rect-check-b"
sha256sum "$temp/rect-check-a" "$temp/rect-check-b" | sed "s|$temp/||g" > "$out/device-check-offline.sha256"
LD_LIBRARY_PATH="$xre/so" ldd -r "$temp/rect-check-a" > "$out/device-check-ldd.txt"
if grep -E 'not found|undefined symbol' "$out/device-check-ldd.txt"; then exit 1; fi
status=0
LD_LIBRARY_PATH="$xre/so" "$temp/rect-check-a" 0 256 28 3 1 "$xre/so/libxpurt.so" "$out/cold-a/rect.bin" 3612 \
    > "$out/device-check-argument-negative.log" 2>&1 || status=$?
test "$status" -eq 1
grep 'rect shape and modes' "$out/device-check-argument-negative.log"
