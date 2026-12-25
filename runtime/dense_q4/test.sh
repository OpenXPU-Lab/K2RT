#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if (( $# != 4 )); then
    echo 'usage: bash test.sh K2RT_ROOT KUNLUN_INSTALL XRE_ROOT OUT' >&2
    exit 2
fi
root=$(realpath -- "$1"); kunlun=$(realpath -- "$2"); xre=$(realpath -- "$3"); out=$(realpath -- "$4")
src=$(cd -- "$(dirname -- "$0")" && pwd)
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
    -I"$root/include" -I"$root/runtime/admission" -isystem "$kunlun/include" -isystem "$xre/include" \
    "$src/dense_q4.cpp" "$src/mock_test.cpp" "$root/runtime/native_arena/arena.cpp" \
    -L"$out" -Wl,-rpath,"$out" -lk2rt -o "$out/mock-test"
"$out/mock-test"
