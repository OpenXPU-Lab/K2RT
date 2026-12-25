#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run with a fresh output directory, never against production DSOs.
set -euo pipefail
if (( $# != 1 && $# != 4 )); then
    echo 'usage: bash test.sh NEW_OUTPUT [COMMON_INCLUDE XRE_INCLUDE RUST_SO]' >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
dense=$(realpath -e "$here/..")
root=$(realpath -e "$dense/../..")
mkdir -- "$1"
out=$(realpath -e "$1")
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -I"$root/include" -I"$dense")
"${CXX:-c++}" "${flags[@]}" "$here/test.cpp" -o "$out/table"
"$out/table"
printf '%s\n' 'PASS Q4 single projection C table contract (host only)'
if (( $# == 1 )); then exit 0; fi
python3 -IB "$here/fixture.py" "$out/mock.cpp"
cp -L -- "$4" "$out/libk2rt.so"
"${CXX:-c++}" "${flags[@]}" -pthread -I"$root/runtime/admission" \
    -isystem "$2" -isystem "$3" \
    "$dense/dense_q4.cpp" "$out/mock.cpp" "$root/runtime/native_arena/arena.cpp" \
    -L"$out" -Wl,-rpath,"$out" -lk2rt -o "$out/compare"
env -i PATH=/usr/bin:/bin LANG=C "$out/compare"
