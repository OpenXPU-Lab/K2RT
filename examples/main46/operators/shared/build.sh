#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 3 ]] || { echo 'usage: bash build.sh K2RT_ROOT NATIVE17_SO NEW_OUT' >&2; exit 2; }
root=$(realpath "$1")
lib=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$3"
out=$(realpath "$3")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$tmp/provider"
[[ $(basename "$lib") =~ ^libk2rt-v04-native(17)?\.so$ ]]
cd "$here"
for side in a b; do
    g++ -O3 -std=c++17 -march=haswell -Wall -Wextra -Werror -fPIC -fno-fast-math -ffp-contract=off \
        -fvisibility=hidden -shared -I"$tmp/provider/include" -I"$tmp/provider/backends/kl1/v04" \
        shared.cpp -L"$(dirname "$lib")" -l:"$(basename "$lib")" -Wl,-z,defs,-z,now -o "$tmp/$side.so"
done
cmp "$tmp/a.so" "$tmp/b.so"
test "$(nm -D --defined-only "$tmp/a.so" | awk '{print $3}')" = k2rt46_shared_v1
readelf -V "$tmp/a.so" | grep K2RT_Q414_1.0
cp "$tmp/a.so" "$out/libshared46.so"
sha256sum "$out/libshared46.so"
