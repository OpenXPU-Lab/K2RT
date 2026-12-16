#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 7 ]] || { echo 'usage: build_gdn.sh K2RT_ROOT NATIVE17_SO M4_IMAGES BASE_ASSETS GDN_IMAGES PACKED NEW_OUT' >&2; exit 2; }
root=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
so=$(realpath "$2")
images=$(realpath "$3")
base=$(realpath "$4")
gdn=$(realpath "$5")
weights=$(realpath "$6")
out=$7
bash "$root/examples/main46/native/build.sh" "$root" "$so" "$images" "$out"
out=$(realpath "$out")
python3 -IB "$here/gdn_stage.py" "$out" "$gdn" "$weights"
for n in encode.bin decode12.bin sdnn.bin fold.bin combine.bin group13.bin fold43e.bin          rom12.bin u_gu.bin u_down.bin params.bin quant.loader.bin onchip.loader.bin; do
    test -f "$base/$n"
    install -m 0644 "$base/$n" "$out/assets/$n"
done
cd "$out/src"
lib="$root/native/kl1"
dense="$root/examples/main45/operators/dense"
ops="$root/examples/main46/operators"
packers=("$lib/native_weight.cpp" "$dense"/{w8k32,out46,w13ew}/pack.cpp "$dense/w13/affine.cpp"
         "$ops"/{iq4,w5}/pack.cpp)
"${CXX:-g++}" -I"$root/examples" -I"$lib" -DK2RT_MOE44_GU=1 -O3 -march=haswell -std=c++17 -pthread -Wall -Wextra -Werror     -fno-fast-math -ffp-contract=off -fPIC -shared -I"$out/provider/backends/kl1/v04"     -I"$out/provider/include" -I"$root/include"     resident.cpp gdn46_native.cpp dispatch.cpp moe45.cpp pack.cpp adapter.cpp iq2s.cpp halfbound.cpp iq3xxs.cpp id18r.cpp wsd43.cpp "${packers[@]}"     -L"$(dirname "$so")" -l:"$(basename "$so")" -ldl -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' -o "$out/libk2rt46-gdn.so"
readelf -V "$out/libk2rt46-gdn.so" | grep -F K2RT_Q414_1.0 >/dev/null
nm -D --defined-only "$out/libk2rt46-gdn.so" | grep -E ' T k2rt46_gdn_v1$'
sha256sum "$out/libk2rt46-gdn.so"
