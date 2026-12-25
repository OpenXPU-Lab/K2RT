#!/usr/bin/env bash
# Diagnostic only. The two shared libraries remain unchanged.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
out=$(realpath "$1")
headers=$(realpath "$2")
sdk_so=$(realpath "$3")
cd "$out"
flags=()
if [[ ${K2RT_ROWS16:-0} == 1 ]]; then flags+=(-DK2RT_ROWS16=1); fi
gcc -std=c11 -O2 -g0 -Wall -Wextra -Werror -I"$root/include" -I"$root/backends/kl1" \
    "${flags[@]}" -isystem "$headers" "$root/tools/kl1/tests/setter.c" -L. -lk2rt-kl1 \
    -Wl,-rpath-link,"$sdk_so" -Wl,-rpath-link,. -Wl,--export-dynamic \
    -Wl,-rpath,'$ORIGIN' -ldl -o k2rt-setter
sha256sum "$root/tools/kl1"/{trace.c,tests/setter.c,tests/build_setter.sh} \
    "$headers/xpu/runtime.h" libk2rt.so libk2rt-kl1.so k2rt-setter
readelf -d k2rt-setter | grep -E 'NEEDED|RPATH|RUNPATH'
nm -D --defined-only k2rt-setter | grep ' T xpu_'
