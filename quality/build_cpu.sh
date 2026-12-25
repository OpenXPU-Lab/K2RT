#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Build into a new, private directory. No external dependencies beyond C++17.
set -eu
umask 077
test "$#" -eq 1
src=$(cd "$(dirname "$0")" && pwd)
mkdir "$1"
out=$(cd "$1" && pwd)
g++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off -fPIC -shared -Wall -Wextra -Werror \
    -Wl,-z,defs -Wl,-z,now -Wl,-z,relro "$src/native/matrix.cpp" -o "$out/fast75.so"
sha256sum "$out/fast75.so"
python3 -IB "$src/tests/native.py" "$out/fast75.so" "$(sha256sum "$out/fast75.so" | cut -d' ' -f1)" --wide
