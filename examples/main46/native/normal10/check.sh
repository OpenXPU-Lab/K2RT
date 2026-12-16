#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=$(realpath "$1")
mode=$(realpath "$2")
test -s "$mode/READY"
here=$(cd "$(dirname "$0")" && pwd)
bash "$mode/native/check_gdn.sh" "$root"
g="$mode/native/gdn"
tmp=$(mktemp -d)
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$tmp/p"
for opt in 0 3; do
    "${CXX:-g++}" -std=c++17 -O"$opt" -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
        -I"$tmp/p/include" -I"$tmp/p/backends/kl1/v04" -I"$g" "$g/gdn46_native.cpp" \
        "$here/test_normal10.cpp" -o "$tmp/check"
    "$tmp/check"
done
