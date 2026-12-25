#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if (( $# == 6 )); then
    set -- "$1" "" "$2" "$3" "$4" "$5" "$6"
fi
if (( $# != 7 )); then
    echo 'usage: bash build.sh K2RT_ROOT [FLASH_PUBLIC] COMMON_PREFIX XRE_PREFIX XDNN_LIB_DIR RUST_SO NEW_OUTPUT' >&2
    exit 2
fi
local_dir=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(realpath -e "$1"); flash=(); common=$(realpath -e "$3"); xre=$(realpath -e "$4")
if [[ -n $2 ]]; then flash=("$(realpath -e "$2")"); fi
xdnn=$(realpath -e "$5"); rust=$(realpath -e "$6"); out=$(realpath -m "$7")
mkdir -- "$out"
sha256sum -c --strict <<PINS
14451915ca70805349dd18da069242d7524775e20ca61eac17a29adedb0dc39d  $common/include/kunlun/k200.h
5287d3c31d5f58e7513147d16af1549ac18edd056698b551b73d6e6e958554bd  $common/lib/libkunlunk200.so
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $xre/lib64/libxpurt.so.1
e97dc7d2ce0f34df8d6584d1e9eb49e22344ce55c2cd2dcc9ff0e9ca88bff0f5  $xdnn/libxpuapi.so
PINS
python3 -IB "$local_dir/render.py" "$root" "${flash[@]}" "$out/source"
cp -L "$rust" "$out/libk2rt.so"
src=$out/source
mkdir -- "$out/a" "$out/b"
for build in a b; do
    "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I"$root/include" -I"$root/runtime/admission" \
        -isystem "$common/include" -isystem "$xre/include" -fPIC -shared -ffile-prefix-map="$src"=. \
        "$src/dense_q4.cpp" "$root/runtime/native_arena/arena.cpp" -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' \
        -Wl,--version-script,"$src/exports.map" -Wl,-rpath-link,"$xdnn:$xre/lib64:$common/lib" \
        -L"$out" -lk2rt -L"$common/lib" -lkunlunk200 -L"$xre/lib64" -l:libxpurt.so.1 -o "$out/$build/libk2rt_dense_q4.so"
done
cmp "$out/a/libk2rt_dense_q4.so" "$out/b/libk2rt_dense_q4.so"
mv "$out/a/libk2rt_dense_q4.so" "$out/libk2rt_dense_q4.so"
rm -- "$out/b/libk2rt_dense_q4.so"
rmdir -- "$out/a" "$out/b"
lib=$out/libk2rt_dense_q4.so
env -u LD_PRELOAD -u LD_AUDIT LD_LIBRARY_PATH="$out:$common/lib:$xdnn:$xre/lib64" ldd -r "$lib" > "$out/ldd.log"
if grep -E 'libggml|not found|undefined symbol' "$out/ldd.log"; then exit 1; fi
python3 -IB "$local_dir/verify-link.py" "$out/ldd.log" "$out/libk2rt.so" "$common" "$xre" "$xdnn"
nm -D --defined-only "$lib" > "$out/exports.txt"
diff -u <(printf '%s\n' 'k2rt_dense_model_q4_get_api@@K2RT_DENSE_Q4_1.0' 'k2rt_dense_q4_get_api@@K2RT_DENSE_Q4_1.0' 'k2rt_flash_get_api@@K2RT_FLASH_1.0') \
    <(awk '$2=="T" {print $3}' "$out/exports.txt" | LC_ALL=C sort)
sha256sum "$lib" "$out/libk2rt.so"
