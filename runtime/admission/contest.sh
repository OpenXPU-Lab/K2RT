#!/usr/bin/env bash
# Input is the candidate directory produced by build.sh. Execute CPU mocks only.
set -euo pipefail
base=$(realpath "$1")
out=$(realpath -m "$2")
sdk=$(realpath "$3")
mkdir "$out"
mkdir "$out/bin" "$out/mock" "$out/cpu"
cp "$base"/fc/bin/{libk2rt.so,libk2rt_card.so,k2rt-card-worker} "$base"/cap/bin/libk2rt_reduce.so "$out/bin/"
cp "$base"/fc/mock/{libk2rt.so,libk2rt_card.so,k2rt-card-worker} "$out/mock/"
grep -aq K2RT_MOCK_FAIL "$out/mock/k2rt-card-worker"
chmod +x "$out/mock/k2rt-card-worker"
sed '/^int main(/,$d' tensor/card_reduce/capacity.cpp > "$out/capacity_helpers.h"
flags=(-std=c++17 -O2 -ffp-contract=off -Iinclude -Itensor/card_reduce -I"$out" -Wall -Wextra -Werror)
libs=(-lk2rt_card -lk2rt -Wl,-rpath,'$ORIGIN',-z,now,-z,defs)
export LD_LIBRARY_PATH="$sdk/xre:$sdk/xtcl/so"
g++ "${flags[@]}" runtime/admission/contest.cpp -L"$out/bin" -lk2rt_reduce "${libs[@]}" -o "$out/bin/k2rt-admission"
ldd -r "$out/bin/k2rt-admission" | tee "$out/link.log"
if grep -Eq 'undefined symbol|not found' "$out/link.log"; then exit 1; fi
unset LD_LIBRARY_PATH
g++ "${flags[@]}" -DK2RT_MOCK_REDUCE -Itensor/card_reduce/mock runtime/admission/contest.cpp \
    tensor/card_reduce/{card,worker}.cpp -L"$out/mock" "${libs[@]}" -l:libcrypto.so.3 -o "$out/mock/k2rt-admission"
sha256sum "$out/bin/"* runtime/admission/contest.{cpp,sh} tensor/card_reduce/capacity.cpp \
  | tee "$out/hashes.log"
(cd "$out/cpu"; printf 'G\n' | timeout 20 ../mock/k2rt-admission 0 >stdout.log 2>stderr.log)
grep -x PASS "$out/cpu/stdout.log"
python3 -B tensor/card_reduce/verify.py 0 "$out/cpu" >"$out/reduce-verified.json"
cat "$out/cpu/contention.csv"
