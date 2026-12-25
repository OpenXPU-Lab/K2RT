#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 3 ]] || { echo 'build-head-cross.sh GGML_INCLUDE PORTABLE_LIBS NEW_DIR' >&2; exit 2; }
umask 077
unset LD_PRELOAD LD_AUDIT
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
inc=$(realpath -e "$1")
lib=$(realpath -e "$2")
mkdir -- "$3"
cd -- "$3"
sha256sum --strict -c <<PINS
3def41d9b0de2a8c806ccc61fdba16b050d022881a6117e30dbce36e6b9566c9  $lib/libggml-base.so.0
26589cc5e745cc34aab58cebdfc2ba97de80e3c69cc17d8bc940021340978a5c  $lib/libggml-cpu.so.0
PINS
mkdir h a b
while read -r hash file; do
    sed 's/\r$//' "$inc/$file" >"h/$file"
    echo "$hash  h/$file" | sha256sum --strict -c -
done < "$here/ggml.sha256"
for out in a b; do
    "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -ffp-contract=off -fno-fast-math \
        "-I$root/include" "-I$root/runtime/dense_q4" "-I$root/runtime/kv_cache/kl1" \
        "-I$root/models/native_stack" -isystem h -Wl,-z,defs,-z,now "-Wl,-rpath-link,$lib" \
        "$here/head_cross.cpp" -L"$lib" -l:libggml-cpu.so.0 -l:libggml-base.so.0 -o "$out/k2rt-head-cross"
done
cmp a/k2rt-head-cross b/k2rt-head-cross
sha256sum a/k2rt-head-cross b/k2rt-head-cross > SHA256SUMS
cat SHA256SUMS
