#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=$(realpath -e "$1"); kl=$(realpath -e "$2"); rust=$(realpath -e "$3"); out=$(realpath -e "$4")
d=$(cd "$(dirname "$0")" && pwd)
auto="$root/tools/hpc/common/build-inputs"
echo "e6904473a53d277df1418351da1363d99c61981d141d6ff72c8b1d90233d6eb7  $auto/fixed.sha256" | sha256sum -c -
python3 -IB "$auto/check.py" fixed "$kl/lib/kunlunk200/kernels"
t=$(mktemp -d)
python3 -IB "$d/images.py" "$5" "$kl/lib/kunlunk200/kernels" > "$t/images.h"
cd "$root"
sha256sum -c - <<'SHA'
4496f74471dab1570d1f63faae5d189be964ed8ff74eb021682e0f6afe698ba6  runtime/dense_q4/dense_q4.cpp
2cb2dd6a32a34e002cd3388d23cb47d1596bbc2657cc491eac365f6538a6ab5c  runtime/dense_q4/native55.cpp
SHA
export LD_LIBRARY_PATH="$rust:$kl/lib:$XDNN/so:$XRE/lib64"
for arm in a b;do
    mkdir "$out/$arm"
    "$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -ffp-contract=off \
       -Iinclude -Iruntime/admission -Iruntime/dense_q4 -isystem "$XRE/include" -isystem "$kl/include" \
       -I"$t" "$d/check.cpp" runtime/native_arena/arena.cpp -L"$rust" -lk2rt -L"$kl/lib" -lkunlunk200 \
       -L"$XRE/lib64" -l:libxpurt.so.1 -ldl -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' -o "$out/$arm/kvcheck57"
done
cd "$out"
cmp a/kvcheck57 b/kvcheck57
sha256sum a/kvcheck57 b/kvcheck57
ldd -r a/kvcheck57 > ldd.log
if grep -Eq 'not found|undefined symbol' ldd.log;then cat ldd.log; exit 1; fi
for i in {0..13};do a/kvcheck57 --plan "$i" ;done > plan.jsonl
if a/kvcheck57 --plan 14;then exit 2;fi
