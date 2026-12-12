#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
    echo 'usage: bash build.sh XRE_INCLUDE XRE_ELF OUT_DIRECTORY' >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
include=$(realpath "$1")
xre=$(realpath "$2")
mkdir -p "$3"
out=$(realpath "$3")
sha256sum -c - <<EOF
a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5  $include/xpu/runtime.h
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $xre
EOF
readelf -d "$xre" | grep -F 'Library soname: [libxpurt.so.1]'
cp "$xre" "$out/libxpurt.so.1"
for arm in a b; do
    c++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -isystem "$include" "$here/fabric.cpp" \
        -L"$out" -l:libxpurt.so.1 -Wl,-z,now '-Wl,-rpath,$ORIGIN' -o "$out/fabric9-$arm"
    sha256sum "$out/fabric9-$arm"
done
cmp "$out/fabric9-a" "$out/fabric9-b"
ldd -r "$out/fabric9-a" > "$out/fabric9-linkage.txt"
cat "$out/fabric9-linkage.txt"
if grep -Eq 'not found|undefined symbol' "$out/fabric9-linkage.txt"; then exit 1; fi
nm -D "$out/fabric9-a" | awk '$NF ~ /^xpu_/ {print}' > "$out/fabric9-symbols.txt"
cat "$out/fabric9-symbols.txt"
if grep -E 'xpu_launch|create_.*_func' "$out/fabric9-symbols.txt"; then exit 1; fi
