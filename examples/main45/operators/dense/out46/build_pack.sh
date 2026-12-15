#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=$(realpath -m "$1")
mkdir "$out"
cd "$out"
for opt in 0 3; do
    g++ -std=c++17 -Wall -Wextra -Werror -ffp-contract=off "-O$opt" -fsanitize=undefined -fno-sanitize-recover=all \
        "$src/pack.cpp" "$src/test_pack.cpp" -o "test-pack-$opt"
    "./test-pack-$opt"
done
g++ -std=c++17 -Wall -Wextra -Werror -ffp-contract=off -O3 -fPIC -c "$src/pack.cpp" -o pack.o
ar rcsD libq6outpack.a pack.o
