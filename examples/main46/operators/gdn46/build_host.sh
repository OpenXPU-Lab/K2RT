#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [ "$#" -ne 4 ]; then
    echo "usage: bash build_host.sh NATIVE17_INCLUDE K2RT_INCLUDE MAIN41_INCLUDE OUT" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$4
mkdir -p "$out"
flags=(-std=c++17 -Wall -Wextra -Werror -I"$1" -I"$2" -I"$3" -fPIC)
san=(-fsanitize=undefined -fno-sanitize-recover=all)
g++ -dumpfullversion
for opt in 0 3; do
    g++ "${flags[@]}" "-O$opt" -fno-stack-protector -c "$here/chain.cpp" -o "$out/chain-O$opt.o"
    if [ -n "$(nm -u "$out/chain-O$opt.o")" ]; then
        nm -u "$out/chain-O$opt.o"
        exit 1
    fi
    g++ "${flags[@]}" "${san[@]}" "-O$opt" "$here/chain.cpp" "$here/test_chain.cpp" -o "$out/test-O$opt"
    "$out/test-O$opt"
done
ar rcsD "$out/libgdn46_chain.a" "$out/chain-O3.o"
g++ -shared -nostdlib -Wl,-z,defs "$out/chain-O3.o" -o "$out/libgdn46_chain.so"
sha256sum "$out"/libgdn46_chain.{a,so} "$here/images.csv"
