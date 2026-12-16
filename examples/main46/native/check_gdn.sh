#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: check_gdn.sh PUBLIC_K2RT_TREE' >&2; exit 2; }
root=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$tmp/provider"
python3 -IB "$here/gdn_stage.py" --check
g="$here/gdn"
mkdir "$tmp/cache-base"
printf '%s\n' '#include "gdn46_native.h"' > "$tmp/cache-base/resident.cpp"
cp "$g/gdn_owner.inc" "$tmp/cache-base/"
python3 -IB "$here/cache_overlay.py" "$tmp/cache-base" "$tmp/cache"
for opt in 0 3; do
    "${CXX:-g++}" -std=c++17 -O"$opt" -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all         -I"$tmp/provider/include" -I"$tmp/provider/backends/kl1/v04" "$g/gdn46_native.cpp" "$g/test_native.cpp" -o "$tmp/native"
    "$tmp/native"
    "${CXX:-g++}" -std=c++17 -O"$opt" -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
        -I"$tmp/provider/include" -I"$tmp/provider/backends/kl1/v04" -I"$tmp/cache" -I"$g" \
        "$g/gdn46_native.cpp" "$g/test_cache.cpp" -o "$tmp/test-cache"
    "$tmp/test-cache"
    "${CXX:-g++}" -std=c++17 -O"$opt" -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all         "$here/../graph/capture_test.cpp" -o "$tmp/capture"
    mkdir "$tmp/record-$opt"
    "$tmp/capture" "$tmp/record-$opt"
done
bash "$here/ppcache/test.sh" "$tmp/provider" "$tmp/cache/gdn_owner.inc" "$g"
