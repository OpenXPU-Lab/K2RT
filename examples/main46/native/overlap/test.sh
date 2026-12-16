#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=$(realpath "$1")
so=$(realpath "$4")
base=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "$3"
out=$(realpath "$3")
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$out/provider"
python3 -IB "$here/stage.py" "$base" "$out/rows"
for arm in original serial overlap; do
    mkdir "$out/$arm"
    cd "$out/$arm"
    sh "$root/examples/main43/native/stage_sources.sh" "$PWD"
    cp "$root"/examples/main45/native/* .
    if [[ $arm == original ]]; then cp "$base"/{moe45.cpp,moe45.h,rows46.h,resident.cpp,plan.inc} .
    else cp "$out"/rows/* .; fi
    cp "$root"/native/kl1/{native_weight.h,stream_batch.h,native_weight.cpp} .
    python3 -IB "$root/examples/main46/native/integrate.py" .
    flag=0
    if [[ $arm == overlap ]]; then flag=1; fi
    flags=(-std=c++17 -O3 -march=haswell -pthread -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
        -DK2RT_MOE44_GU=1 -DK2RT52_OVERLAP="$flag" -I. -I"$root/include" -I"$root/examples"
        -I"$out/provider/include" -I"$out/provider/backends/kl1/v04")
    "${CXX:-g++}" "${flags[@]}" -DK2RT52_TRACE=1 -fsanitize=undefined -fno-sanitize-recover=all \
        -ffunction-sections -fdata-sections -Wl,--gc-sections "$here/tests/test_rows.cpp" moe45.cpp -ldl -o test
    MOE52_DELAY=1 timeout 45 ./test >trace.txt 2>timeline.log || { tail -20 timeline.log; exit 1; }
    timeout 45 ./test >plain.txt 2>plain.log || { tail -20 plain.log; exit 1; }
    cmp trace.txt plain.txt
    sha256sum trace.txt
    if [[ "$arm" != original ]]; then
        python3 -IB "$here/evidence.py" timeline.log --require-overlap="$flag"
        python3 -IB "$here/evidence.py" plain.log
        echo 'Host test plain'
        grep '^K52 prep ' plain.log
        echo 'Host test delayed'
        grep '^K52 prep ' timeline.log
    fi
    cmp "$out/original/trace.txt" trace.txt
done

for arm in serial overlap; do
    cd "$out/$arm"
    dense="$root/examples/main45/operators/dense"
    packers=(native_weight.cpp "$dense"/{w8k32,out46,w13ew}/pack.cpp "$dense/w13/affine.cpp"
             "$root"/examples/main46/operators/{iq4,w5}/pack.cpp)
    for pass in a b; do
        active=0
        if [[ $arm == overlap ]]; then active=1; fi
        "${CXX:-g++}" -I. -I"$root/examples" -DK2RT_MOE44_GU=1 -DK2RT52_OVERLAP="$active" -DK2RT52_TRACE=0 \
            -O3 -march=haswell -std=c++17 -pthread -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
            -fPIC -shared -I"$out/provider/backends/kl1/v04" -I"$out/provider/include" -I"$root/include" \
            resident.cpp dispatch.cpp moe45.cpp pack.cpp adapter.cpp iq2s.cpp halfbound.cpp \
            iq3xxs.cpp id18r.cpp wsd43.cpp "${packers[@]}" -L"$(dirname "$so")" -l:"$(basename "$so")" \
            -ldl -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' -o "lib$pass.so"
        nm -D --defined-only "lib$pass.so" | grep -E ' T k2rt46_top8_rows_v1$'
    done
    cmp liba.so libb.so
    sha256sum liba.so
done
