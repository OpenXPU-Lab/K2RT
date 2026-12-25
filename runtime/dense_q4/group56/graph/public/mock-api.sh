#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
root=$(realpath -e "$1")
kl=$(realpath -e "$2")
layer=$(realpath -e "$3")
src=$(realpath -e "$4")
cd "$(mktemp -d)"
echo "e3bc65d2bb4884ad32d9d7899789384783d48e07c0563bcff5d694cd1d5be7da  $layer/mock_test.cpp"|sha256sum -c -
sed -e 's/^int main() {/void base_tests() {/' "$layer/mock_test.cpp" >test.cpp
echo >>test.cpp
cat "$d/mock-api.inc" >>test.cpp
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I"$src" \
  -I"$root/include" -I"$root/runtime/admission" -isystem "$kl/include" -isystem "$XRE/include" \
  "$src/dense_q4.cpp" test.cpp "$root/runtime/native_arena/arena.cpp" \
  -L"$layer/out" -Wl,-rpath,"$layer/out" -lk2rt -o test
./test
