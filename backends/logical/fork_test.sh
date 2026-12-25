#!/usr/bin/env bash
# Run from K2RT root with the directory containing bin/ and mock/.
set -euo pipefail
mock=$(realpath "$1/mock")
temp=$(mktemp -d)
cp "$mock/"{libk2rt.so,libk2rt_card.so,k2rt-card-worker} "$temp/"
grep -aq K2RT_MOCK_FAIL "$temp/k2rt-card-worker"
chmod +x "$temp/k2rt-card-worker"
g++ -std=c++17 -Wall -Wextra -Werror -O2 -Iinclude backends/logical/fork_test.cpp \
   -L"$temp" -lk2rt_card -Wl,-rpath,'$ORIGIN' -o "$temp/fork_test"
sha256sum backends/logical/fork_test.{sh,cpp} "$temp/"*
timeout 20 "$temp/fork_test"
