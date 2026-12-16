#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 5 ]] || { echo 'usage: build.sh PUBLIC_TREE COMBINED_XRE_HEADERS XRE_ELF RUST_OWNER_SO NEW_OUT' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$1")
headers=$(realpath "$2")
xre=$(realpath "$3")
owner=$(realpath "$4")
mkdir -- "$5"
out=$(realpath "$5")
export LC_ALL=C K2RT_ENABLE_SDNN_BIND=1 K2RT_ENABLE_PAIR_STUDY=0 K2RT_ENABLE_TIER9=0
unset LD_PRELOAD LD_LIBRARY_PATH
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$out/source"
cd "$out/source"
git apply -p2 --check "$here/provider64.patch"
git apply -p2 "$here/provider64.patch"
(
    cd "$out"
    for copy in a b; do
        sh "$out/source/backends/kl1/v04/build.sh" "$headers" "$xre" "$owner" "$out/$copy"
    done
    cmp a/libk2rt-v04-native.so b/libk2rt-v04-native.so
    nm -D --defined-only a/libk2rt-v04-native.so | awk '{print $2,$3}' > exports.txt
    sha256sum a/libk2rt-v04-native.so b/libk2rt-v04-native.so
)
