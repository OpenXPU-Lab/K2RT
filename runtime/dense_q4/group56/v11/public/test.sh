#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -f "$tmp/fixture.inc" "$tmp/mock" "$tmp/abi" && rmdir "$tmp"' EXIT
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -pthread -ffp-contract=off -I"$tmp" -I"$1" -I"$2" -I"$3/include" -isystem "$4/include" -I"$5")
sed -e '/^int main()/,$d' \
    -e '/^std::string order;/a CommonQ4Statistics test_stats{}; CommonQ4ActivationStatistics test_acts{};' \
    -e '/^    order+="GUD"/i\    test_stats.calls++;' \
    -e '/^    \*l.impl_=/i\    test_acts.prepare_calls++;' \
    -e '/^    common_q4_matmul(ws,pd,y,w,/i\    test_acts.prepared_matmuls++;' "$1/mock.cpp" > "$tmp/fixture.inc"
"$CXX" "${flags[@]}" "$d/test.cpp" -o "$tmp/mock"
"$tmp/mock"
"$CXX" "${flags[@]}" "$d/abi.cpp" -L"$6" -L"$4/lib" -lk2rt_dense_q4 -lkunlunk200 -o "$tmp/abi"
"$tmp/abi"
