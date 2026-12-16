#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 2 ]] || { echo 'usage: build.sh PUBLIC_K2RT_TREE NEW_OUTPUT' >&2; exit 2; }
root=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "$2"
out=$(realpath "$2")
dense="$root/examples/main45/operators/dense"
ops="$root/examples/main46/operators"
for arm in a b; do
    "${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off -shared -fPIC -Wl,-z,defs,-z,now         -I"$dense/w13" "$here/q4_ew.cpp" "$here/q5_verify.cpp" "$dense/w13/affine.cpp"         "$ops/w5/pack.cpp" "$dense/out46/pack.cpp" "$ops/iq4/pack.cpp" -o "$out/gdn46pack-$arm.so"
done
cmp "$out/gdn46pack-a.so" "$out/gdn46pack-b.so"
sha256sum "$out/gdn46pack-a.so"
