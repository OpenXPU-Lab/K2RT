#!/usr/bin/env sh
set -eu

if [ "$#" -ne 3 ]; then
    echo "usage: sh check_xre_abi.sh XRE_ARCHIVE MEMBER_ROOT SHARED_LIBRARY_MEMBER" >&2
    exit 2
fi
code=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
mkdir -p "$tmp/include/xpu"
sha256sum "$1"
for header in defs.h runtime.h; do
    tar -xOf "$1" "$2/include/xpu/$header" > "$tmp/include/xpu/$header"
    sha256sum "$tmp/include/xpu/$header"
done
tar -xOf "$1" "$3" > "$tmp/libxpurt.so"
sha256sum "$tmp/libxpurt.so"
readelf -h -n -d "$tmp/libxpurt.so"
readelf -Ws "$tmp/libxpurt.so" > "$tmp/exports"
for symbol in xpu_create_cl_func xpu_launch_config xpu_launch_argument_set xpu_launch_async \
    xpu_wait xpu_set_device xpu_current_device xpu_stream_create xpu_stream_destroy \
    xpu_malloc xpu_free xpu_memcpy; do
    awk -v symbol="$symbol" '$4=="FUNC" && $7!="UND" && $8==symbol {print; found=1}
        END {if (!found) exit 1}' "$tmp/exports"
done
printf '\nPossible function handle releases in public headers and C symbols\n'
grep -Ei '(destroy|release|delete|free)[[:alnum:]_]*(func|kernel)|(func|kernel)[[:alnum:]_]*(destroy|release|delete|free)' \
    "$tmp/include/xpu/runtime.h" || true
awk '$4=="FUNC" && $7!="UND" && $8~/^xpu_/ && \
    $8~/((destroy|release|delete|free).*(func|kernel)|(func|kernel).*(destroy|release|delete|free))/' "$tmp/exports"
printf '\nHeader contracts for registration, setter bytes and same-thread device/stream selection\n'
grep -n -B 4 -A 11 -E 'param_dword_size|^DLL_PUBLIC int xpu_launch_argument_set|^DLL_PUBLIC int xpu_set_device|^DLL_PUBLIC int xpu_launch_async' \
    "$tmp/include/xpu/runtime.h"
for symbol in xpu_create_cl_func xpu_launch_argument_set; do
    objdump -dr --disassemble="$symbol" "$tmp/libxpurt.so"
done
cc -std=gnu11 -Wall -Wextra -Werror -I"$tmp/include" -I"$code/../../../include" \
    -O2 -c "$code/archived_xre_check.c" -o "$tmp/v03-abi.o"
printf '\nCompile-only adapter relocations\n'
readelf -rW "$tmp/v03-abi.o"
echo ARCHIVED_XRE_ABI_COMPILE_PASS_NO_SDK_CALLS
