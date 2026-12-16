#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 3 ]] || { echo 'usage: test.sh ABI_TREE GDN_OWNER_INC GDN_NATIVE_DIR' >&2; exit 2; }
abi=$(realpath "$1")
owner=$(realpath "$2")
native=$(realpath "$3")
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
python3 -B "$here/overlay.py" "$owner" "$tmp/gdn_owner.inc"
for opt in 0 3; do
    "${CXX:-g++}" -std=c++17 -O"$opt" -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all       -I"$tmp" -I"$native" -I"$abi/backends/kl1/v04" -I"$abi/include"       "$here/test.cpp" "$native/gdn46_native.cpp" -o "$tmp/test"
    "$tmp/test" token
    "$tmp/test" batch
done
