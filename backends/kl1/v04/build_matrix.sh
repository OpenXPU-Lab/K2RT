#!/bin/sh
# Private provider build with the XDNN numerical contract enabled.
set -eu
code=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
sdk=$(realpath "$1")
owner=$(realpath "$2")
out=$(realpath -m "$3")
sh "$code/build.sh" "$sdk/xre/include" "$sdk/xre/so/libxpurt.so" "$owner" "$out"
matrix="$code/../../../tensor/kl1_matrix"
fast_dual=${4:-0}
case "$fast_dual" in 0|1) ;; *) exit 2 ;; esac
if [ "${K2RT_ENABLE_SDNN_BIND:-0}" = 1 ]; then
    set -- -DK2RT_ENABLE_SDNN_BIND
else
    set --
fi
cc "$@" -std=c11 -O3 -fPIC -pthread -Wall -Wextra -Werror -DK2RT_ENABLE_XDNN_MATRIX=1 \
  -I"$sdk/xre/include" -I"$code/../../../include" -c "$code/provider.c" -o "$out/abi/provider-matrix.o"
c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -fPIC -pthread \
  -DK2RT_ENABLE_FAST_DUAL="$fast_dual" -isystem "$sdk/xre/include" -isystem "$sdk/xdnn/include" -c "$matrix/matrix_c.cpp" -o "$out/abi/matrix.o"
c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -fPIC -c "$matrix/triple_c.cpp" -o "$out/abi/triple.o"
c++ -shared -pthread "$out/abi/triple.o" "$out/abi/provider-matrix.o" "$out/abi/matrix.o" "$out/abi/archived_owner.o" \
  -L"$out" -lk2rt "$sdk/xdnn/so/libxpuapi.so" -l:libxpurt.so.1 -l:libcrypto.so.3 -ldl \
  -Wl,-z,defs -Wl,-z,now '-Wl,-rpath,$ORIGIN' "-Wl,-rpath-link,$sdk/xre/so" \
  -Wl,--version-script,"$code/exports.map" -o "$out/libk2rt-v04-native.so"
readelf -d "$out/libk2rt-v04-native.so"
nm -D --defined-only "$out/libk2rt-v04-native.so"
