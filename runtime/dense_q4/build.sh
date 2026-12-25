#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ ${1:-} == --stack ]]; then
    shift
    here=$(cd -- "$(dirname -- "$0")" && pwd)
    exec python3 -IB "$here/build_stack.py" "$@"
fi
if (( $# != 4 )); then
    echo 'usage: bash build.sh K2RT_ROOT KUNLUN_INSTALL XRE_ROOT OUT' >&2; exit 2
fi
root=$(realpath -- "$1"); kunlun=$(realpath -- "$2"); xre=$(realpath -- "$3")
out=$(realpath -m -- "$4"); src=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$out"
export CARGO_TARGET_DIR="$out/rust-target"
cargo build --release --locked --offline --manifest-path "$root/Cargo.toml"
cp -- "$CARGO_TARGET_DIR/release/libk2rt.so" "$out/libk2rt.so"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -pthread -I"$root/include" -I"$root/runtime/admission")
sdk=(-isystem "$xre/include" -isystem "$kunlun/include")
link=(-Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' -L"$out")
"${CXX:-c++}" "${flags[@]}" "${sdk[@]}" -fPIC -shared "$src/dense_q4.cpp" "$root/runtime/native_arena/arena.cpp" \
    "${link[@]}" -Wl,--version-script,"$src/exports.map" -lk2rt -L"$kunlun/lib" -lkunlunk200 \
    -L"$xre/lib64" -l:libxpurt.so.1 -o "$out/libk2rt_dense_q4.so"
"${CXX:-c++}" "${flags[@]}" "$src/native55.cpp" "${link[@]}" \
    -Wl,-rpath-link,"$kunlun/lib",-rpath-link,"$xre/lib64" -lk2rt_dense_q4 -ldl -o "$out/native55"
printf '#include "k2rt_model_q4.h"\nint main(void) { return sizeof(k2rt_model_q4_api_v1) == 0; }\n' | \
    "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -I"$root/include" -I"$src" -x c -fsyntax-only -
export LD_LIBRARY_PATH="$out:$kunlun/lib:$xre/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd -r "$out/libk2rt_dense_q4.so" > "$out/ldd.log"
if grep -Eq 'not found|undefined symbol' "$out/ldd.log"; then cat "$out/ldd.log"; exit 1; fi
"$out/native55" --abi
"$out/native55" --abi11
"$out/native55" --abi12
sha256sum "$out/native55" "$out/libk2rt_dense_q4.so" "$out/libk2rt.so"
