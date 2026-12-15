#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 1 ]] || { echo 'usage: test.sh K2RT_ROOT' >&2; exit 2; }
root=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$tmp/provider17"
for opt in 0 3; do
    "${CXX:-g++}" -std=c++17 "-O$opt" -Wall -Wextra -Werror -fsanitize=undefined \
        -fno-sanitize-recover=all -I"$root/include" -I"$tmp/provider17/include" \
        -I"$tmp/provider17/backends/kl1/v04" "$here/owner.cpp" "$here/test_owner.cpp" -o "$tmp/test-owner"
    "$tmp/test-owner"
    printf 'GDN owner: 11 cases passed at -O%s with UBSan\n' "$opt"
done
