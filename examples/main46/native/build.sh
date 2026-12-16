#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 4 ]] || { echo 'usage: bash build.sh K2RT_ROOT NATIVE17_SO M4_IMAGES NEW_OUT' >&2; exit 2; }
root=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
so=$(realpath "$2")
images=$(realpath "$3")
mkdir -- "$4"
out=$(realpath "$4")
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$out/provider"
python3 -IB "$here/stage.py" "$root" "$out/rows"
python3 -IB "$here/loaders.py" "$images" "$out/assets"
mkdir "$out/src"
sh "$root/examples/main43/native/stage_sources.sh" "$out/src"
cp "$root"/examples/main45/native/* "$out/src/"
cp "$out"/rows/* "$out/src/"
cd "$out/src"
python3 -IB "$here/integrate.py" .
lib="$root/native/kl1"
dense="$root/examples/main45/operators/dense"
packers=("$lib/native_weight.cpp" "$dense"/{w8k32,out46,w13ew}/pack.cpp "$dense/w13/affine.cpp"
         "$here"/../operators/{iq4,w5}/pack.cpp)
"${CXX:-g++}" -I"$root/examples" -I"$lib" -DK2RT_MOE44_GU=1 -O3 -march=haswell -std=c++17 -pthread -Wall -Wextra -Werror \
    -fno-fast-math -ffp-contract=off -fPIC -shared -I"$out/provider/backends/kl1/v04" \
    -I"$out/provider/include" -I"$root/include" \
    resident.cpp dispatch.cpp moe45.cpp pack.cpp adapter.cpp iq2s.cpp halfbound.cpp iq3xxs.cpp id18r.cpp wsd43.cpp "${packers[@]}" \
    -L"$(dirname "$so")" -l:"$(basename "$so")" -ldl -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' -o "$out/libk2rt46.so"
cd "$out"
readelf -V libk2rt46.so | grep -F K2RT_Q414_1.0 >/dev/null
for sym in k2rt41_open_v1 k2rt41_close_v1 k2rt41_top8_v1 k2rt44_head_v1 k2rt46_top8_rows_v1; do
    nm -D --defined-only libk2rt46.so | grep -E " T $sym$"
done
sha256sum libk2rt46.so
