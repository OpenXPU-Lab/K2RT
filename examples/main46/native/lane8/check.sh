#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 2 ]] || { echo 'usage: check.sh ABI_TREE GENERATED_MODE' >&2; exit 2; }
abi=$(realpath "$1")
mode=$(realpath "$2")
test -s "$mode/READY" || test -s "$mode/HOST_ONLY"
here=$(cd "$(dirname "$0")" && pwd)
g="$mode/native/gdn"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
for opt in 0 3; do
    "${CXX:-g++}" -std=c++17 -O"$opt" -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all         -I"$abi/include" -I"$abi/backends/kl1/v04" -I"$g" "$g/gdn46_native.cpp"         "$here/test_lane8.cpp" -o "$tmp/check"
    "$tmp/check"
done
