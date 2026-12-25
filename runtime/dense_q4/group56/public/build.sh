#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=$(realpath -e "$1"); kl=$(realpath -e "$2"); rust=$(realpath -e "$3"); out=$(realpath -e "$4")
d=$(cd "$(dirname "$0")" && pwd)
auto="$root/tools/hpc/common/build-inputs"
echo "e6904473a53d277df1418351da1363d99c61981d141d6ff72c8b1d90233d6eb7  $auto/fixed.sha256" | sha256sum -c -
python3 -IB "$auto/check.py" fixed "$kl/lib/kunlunk200/kernels"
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
       "$d/bench.cpp" runtime/native_arena/arena.cpp -L"$rust" -lk2rt -L"$kl/lib" -lkunlunk200 \
       -L"$XRE/lib64" -l:libxpurt.so.1 -ldl -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' -o "$out/$arm/ffn56"
done
cd "$out"
cmp a/ffn56 b/ffn56
sha256sum a/ffn56 b/ffn56
ldd -r a/ffn56 > ldd.log
if grep -Eq 'not found|undefined symbol' ldd.log;then cat ldd.log; exit 1; fi
a/ffn56 --abi
for f in 5632 6144;do
  for m in 1 3 127 128 129 511 512;do a/ffn56 --plan "$f" "$m"; done
done | tee plans.jsonl
if a/ffn56 --plan 5633 1 || a/ffn56 --plan 6144 513;then exit 1;fi
