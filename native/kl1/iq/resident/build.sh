#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Link against the original owner's independently prepared Q414 and weight archive.
set -euo pipefail
export LC_ALL=C
if [[ $# != 3 && $# != 5 ]]; then
    echo "usage: bash build.sh Q414_SOURCE PIC_WEIGHT_ARCHIVE NEW_OUTPUT [NATIVE17_SO M4_IMAGES]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
lib=$(realpath "$here/../..")
abi=$(realpath "$1")
weights=$(realpath "$2")
test -f "$weights"
(
    cd "$abi"
    sha256sum -c - <<'PINS'
6d539e45332f32b03ca9124811bc7bf4b5ea5f212bef16df358ab89071cc113e  backends/kl1/v04/provider.h
314f3637784a583ef5acb43bfe51decc0a14dcc873ea3992843f757f274f14c5  include/k2rt.h
85a68999c31dce1236f2b7d4675acf7983f9a14762f8e47298b8ee6436efc9eb  include/k2rt_buffer.h
PINS
)
mkdir -- "$3"
out=$(realpath "$3")
if [[ $# == 5 ]]; then
    so=$(realpath "$4")
    test -f "$so"
    images=$(realpath "$5")
fi
cd "$here"
flags=(-I"$lib" -I"$here/../host" -I"$abi/backends/kl1/v04" -I"$abi/include" -I"$lib/../../include"
       -DK2RT_MOE44_GU=1 -std=c++17 -pthread -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
cxx=${CXX:-g++}
"${CC:-cc}" -Wall -Wextra -Werror -std=c11 -fsyntax-only -x c rows46.h
for opt in 0 3; do
    "$cxx" "${flags[@]}" "-O$opt" -fsanitize=undefined -fno-sanitize-recover=all \
        -ffunction-sections -fdata-sections -Wl,--gc-sections \
        test_rows.cpp moe45.cpp "$weights" -ldl -o "$out/test-$opt"
    "$out/test-$opt"
done
if [[ $# == 3 ]]; then exit 0; fi
nm -D --defined-only "$so" > "$out/native17.exports"
for sym in launch probe_aperture bind_sd; do
    grep -F "k2rt_v04_${sym}@@K2RT_Q414_1.0" "$out/native17.exports"
done
if grep -Eq 'k2rt_v04_workspace_(alloc|budget)@|@@K2RT_V04_' "$out/native17.exports"; then exit 1; fi
python3 -IB "$here/loaders.py" "$images" "$out/assets"
"$cxx" "${flags[@]}" -O3 -march=haswell -fPIC -shared \
    resident.cpp dispatch.cpp moe45.cpp pack.cpp adapter.cpp iq2s.cpp halfbound.cpp iq3xxs.cpp id18r.cpp \
    "$weights" -L"$(dirname "$so")" -l:"$(basename "$so")" -ldl -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' \
    -o "$out/libk2rt46.so"
readelf -d "$out/libk2rt46.so" | grep -F "Shared library: [$(basename "$so")]" >/dev/null
readelf -V "$out/libk2rt46.so" | grep -F K2RT_Q414_1.0 >/dev/null
nm -D --defined-only "$out/libk2rt46.so" > "$out/exports"
for sym in k2rt41_open_v1 k2rt41_close_v1 k2rt41_top8_v1 k2rt44_head_v1 k2rt46_top8_rows_v1; do
    grep -E " T $sym$" "$out/exports"
done
sha256sum "$weights" "$so" "$out/libk2rt46.so"
