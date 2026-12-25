#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the one Dense DSO with the original Flash consumer and the opt-in KV table.
set -euo pipefail
if (( $# != 7 )) && { (( $# != 8 )) || [[ $8 != --groups && $8 != --capture ]]; }; then
    echo 'usage: build.sh ROOT COMMON_PREFIX XRE_PREFIX XDNN_LIB_DIR RUST_SO short|long NEW_OUTPUT [--groups|--capture]' >&2
    exit 2
fi
root=$(realpath -e "$1")
common=$(realpath -e "$2")
xre=$(realpath -e "$3")
xdnn=$(realpath -e "$4")
rust=$(realpath -e "$5")
case "$6" in short) long=0;; long) long=1;; *) exit 2;; esac
here=$(cd -- "$(dirname -- "$0")" && pwd)
direct=$root/runtime/dense_q4/flash
sha256sum -c --strict <<PINS
14451915ca70805349dd18da069242d7524775e20ca61eac17a29adedb0dc39d  $common/include/kunlun/k200.h
5287d3c31d5f58e7513147d16af1549ac18edd056698b551b73d6e6e958554bd  $common/lib/libkunlunk200.so
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $xre/lib64/libxpurt.so.1
e97dc7d2ce0f34df8d6584d1e9eb49e22344ce55c2cd2dcc9ff0e9ca88bff0f5  $xdnn/libxpuapi.so
e5c960f6674c2990e776c4a93483157bf2a0a092c9174c1365de85547b8e9db7  $direct/verify-link.py
PINS
mkdir -- "$7"
out=$(realpath -e "$7")
python3 -IB "$here/render.py" "$root" "$out/source" "${@:8}"
cp -L "$rust" "$out/libk2rt.so"
cd "$out"
src=$out/source
for build in a b; do
    mkdir "$build"
    "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -DK2RT_LONG59_V2=$long -pthread \
        -I"$root/include" -I"$root/runtime/admission" -isystem "$common/include" -isystem "$xre/include" \
        -fPIC -shared -ffile-prefix-map="$src"=. "$src/dense_q4.cpp" "$root/runtime/native_arena/arena.cpp" \
        -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' -Wl,--version-script,"$src/exports.map" \
        -Wl,-rpath-link,"$xdnn:$xre/lib64:$common/lib" -L"$out" -lk2rt -L"$common/lib" -lkunlunk200 \
        -L"$xre/lib64" -l:libxpurt.so.1 -o "$build/libk2rt_dense_q4.so"
done
lib=$out/libk2rt_dense_q4.so
cmp a/libk2rt_dense_q4.so b/libk2rt_dense_q4.so
cp a/libk2rt_dense_q4.so "$lib"
env -u LD_PRELOAD -u LD_AUDIT LD_LIBRARY_PATH="$out:$common/lib:$xdnn:$xre/lib64" ldd -r "$lib" > ldd.log
if grep -E 'libggml|undefined symbol|not found' ldd.log; then exit 1; fi
python3 -IB "$direct/verify-link.py" "$out/ldd.log" "$out/libk2rt.so" "$common" "$xre" "$xdnn"
nm -D --defined-only "$lib" > exports.txt
diff -u <(printf '%s\n' 'k2rt_block_get_api@@K2RT_BLOCK_1.0' 'k2rt_dense_model_q4_get_api@@K2RT_DENSE_Q4_1.0' \
    'k2rt_dense_q4_get_api@@K2RT_DENSE_Q4_1.0' 'k2rt_flash_get_api@@K2RT_FLASH_1.0' \
    'k2rt_gqa_get_api@@K2RT_GQA_1.0' 'k2rt_kv_get_api@@K2RT_KV_1.0' \
    'k2rt_stack_get_api@@K2RT_STACK_1.0') <(awk '$2=="T" {print $3}' exports.txt | LC_ALL=C sort)
sha256sum "$lib" "$out/libk2rt.so"
