#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/test"; rmdir "$tmp"' EXIT
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -pedantic -pthread -O1 -g0 -fno-fast-math \
  -fsanitize=undefined -fno-sanitize-recover=all test_verify.cpp -o "$tmp/test"
"$tmp/test"
