#!/bin/bash
set -euo pipefail
root=tensor/xdnn/w8_resident
out=$(realpath "$1")
g++ -std=c++17 -O2 -mf16c -Wall -Wextra -Werror -ffp-contract=off -pthread \
  -DK2RT_WITH_W8A16 -DK2RT_WITH_W8_RESIDENT -DK2RT_RESIDENT_MOCK \
  -Iinclude -Iruntime/pool_compute/mock -include "$root/mock.hpp" \
  runtime/pool_compute/kl1.cpp "$root/check.cpp" -L"$out" -lk2rt \
  -Wl,--enable-new-dtags,-rpath,'$ORIGIN' -Wl,-z,defs -o "$out/resident-mock"
export LD_LIBRARY_PATH="$out"
readelf -d "$out/resident-mock" > "$out/mock-deps.log"
if grep -E 'xpuapi|xpurt|k2rt-w8-dev' "$out/mock-deps.log";then exit 1;fi
LD_LIBRARY_PATH="$out/default" "$out/resident-mock" 1 no-extension | tee "$out/mock-default.log"
grep -q MOCK_DEFAULT_REJECT "$out/mock-default.log"
for m in 1 8;do
    "$out/resident-mock" "$m" | tee "$out/mock-$m.log"
    grep -q MOCK_RESIDENT_PASS "$out/mock-$m.log"
done
for fault in submit reduce wait;do
    log="$out/mock-$fault.log"
    K2RT_MOCK_FAIL="$fault" "$out/resident-mock" 1 | tee "$log"
    grep -q MOCK_UNPUBLISHED "$log"
    if grep -Eq 'MOCK free|MOCK destroy' "$log";then exit 1;fi
done
sha256sum "$root"/* "$out/resident-mock" "$out/libk2rt.so" "$out"/mock-*.log > "$out/mock.sha256"
