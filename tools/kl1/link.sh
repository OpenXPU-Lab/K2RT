#!/usr/bin/env bash
# Link only. No device operations or test substitute in this script.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
src="$root/backends/kl1"
out=$(realpath "$1")
xre=$(realpath "$2")
cd "$out"
gcc -dumpfullversion
g++ -dumpfullversion
table=d6c0b431bd7b8e7efb2733608880189571fef2bd4a078363a2c90a2cb604088b
if [[ ${K2RT_ROWS16:-0} == 1 ]]; then
    table=8be5646d3ee77f2e62f228ad2b9915d789ec9a7ca2bf7e52d5f62aa51b787197
fi
echo "a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5  $xre/include/xpu/runtime.h
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $xre/so/libxpurt.so
$table  qimages.h" | sha256sum -c -
cc=(gcc -std=c11 -O2 -g0 -Wall -Wextra -Werror -fPIC -I. -I"$root/include" -I"$src" -isystem "$xre/include")
if [[ ${K2RT_CODE_AUDIT:-0} == 1 ]]; then cc+=(-DK2RT_CODE_AUDIT=1); fi
if [[ ${K2RT_ROWS16:-0} == 1 ]]; then cc+=(-DK2RT_ROWS16=1); fi
sha256sum "$src"/{kl1.h,internal.h,xre.c,run.c} "$root"/include/{k2rt.h,k2rt_buffer.h} \
          "$root"/tools/kl1/{link.sh,cli.c} libkl1hal.a libk2rt.so qimages.h
"${cc[@]}" -c "$src/xre.c" "$src/run.c" "$root/tools/kl1/cli.c"
link=(run.o xre.o libkl1hal.a -L. -lk2rt -L"$xre/so" -lxpurt -Wl,-rpath,'$ORIGIN' -Wl,-z,defs -pthread -lm -ldl)
g++ cli.o "${link[@]}" -o k2rt-kl1
g++ -shared "${link[@]}" -Wl,--exclude-libs,ALL -o libk2rt-kl1.so
built=(k2rt-kl1 libk2rt-kl1.so)
if [[ -f trace.c ]]; then
    "${cc[@]}" -c trace.c
    wrap=()
    for symbol in memcpy malloc free set_device stream_create stream_destroy create_cl_func launch_config launch_argument_set launch_async wait; do
        wrap+=("-Wl,--wrap=xpu_$symbol")
    done
    g++ cli.o trace.o "${wrap[@]}" "${link[@]}" -o k2rt-trace
    g++ -shared trace.o "${wrap[@]}" "${link[@]}" -Wl,--exclude-libs,ALL -o libk2rt-kl1-trace.so
    built+=(k2rt-trace libk2rt-kl1-trace.so)
fi
for artifact in "${built[@]}"; do
    sha256sum "$artifact"
    readelf -d "$artifact" | grep -E 'NEEDED|RPATH|RUNPATH'
    nm --defined-only "$artifact" | grep -E ' (__wrap_xpu_[^ ]+|k2rt_kl1_(open_buffers|run_one)|kl1_hal_run)$'
done
