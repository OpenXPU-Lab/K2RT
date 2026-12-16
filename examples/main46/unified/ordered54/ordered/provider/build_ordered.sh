#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Supply the original assembled MAIN46 m43ord01 source directory and a new overlay.
set -euo pipefail
src=$(realpath "$1")
overlay=$(realpath "$2")
mkdir -- "$3"
out=$(realpath "$3")
cd "$src"
printf '%s  %s\n' edc16912366dc53564c9985c5790c8a74406953ba0404718d1c6f630f2c1a3fa runtime/libk2rt-v04-native.so | sha256sum -c
# Compile in a separate tree. Never update the active joint installation.
mkdir "$out/src"
find . -type f \( -name '*.cpp' -o -name '*.inc' -o -name '*.h' -o -name '*.hpp' \) -exec cp --parents '{}' "$out/src/" \;
cd "$out/src"
cp "$overlay"/{resident.cpp,moe45.cpp,moe45.h} .
for pass in a b; do
    g++ -ffp-contract=off -fno-fast-math -DK2RT_MOE44_GU=1 -DK2RT52_OVERLAP=1 -DK2RT52_TRACE=1 \
      -O3 -march=haswell -std=c++17 -pthread -Werror -Wall -Wextra -fPIC -shared \
      resident.cpp gdn46_native.cpp moe45.cpp dispatch.cpp pack.cpp adapter.cpp iq2s.cpp halfbound.cpp iq3xxs.cpp id18r.cpp wsd43.cpp \
      -I. native_weight.cpp main45/operators/dense/{w8k32,w13ew,out46}/pack.cpp main45/operators/dense/w13/affine.cpp \
      main46/operators/{iq4,w5}/pack.cpp hc.cpp shared.cpp -o "$out/$pass.so" -L"$src/runtime" -lk2rt-v04-native -ldl -Wl,-z,defs,-z,now
done
cmp "$out/a.so" "$out/b.so"
sha256sum "$out/a.so"
nm -D --defined-only "$out/a.so" | grep -E ' T k2rt46_top8_rows_v1$'
for name in gdn qsa_direct hc_shared_host; do
    nm -D --defined-only "$out/a.so" | grep -E " T k2rt46_${name}_v1$"
done
