#!/usr/bin/env sh
set -eu

if [ "$#" -ne 3 ]; then
    echo 'usage: sh check-sdk.sh XRE_INCLUDE XRE_ELF OUTPUT_DIRECTORY' >&2
    exit 2
fi
code=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
include=$(realpath "$1")
sdk=$(realpath "$2")
mkdir -p "$3"
out=$(realpath "$3")

source_file=provider.c
if [ "${K2RT_ENABLE_PAIR_STUDY:-0}" = 1 ]; then
    source_file=study_pair.c
fi
set --
if [ "${K2RT_ENABLE_SDNN_BIND:-0}" = 1 ]; then
    set -- -DK2RT_ENABLE_SDNN_BIND
fi
if [ "${K2RT_ENABLE_TIER9:-0}" = 1 ]; then
    set -- "$@" -DK2RT_ENABLE_TIER9
fi
cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -pthread "$@" \
    -I"$include" -I"$code/../../../include" -c "$code/$source_file" -o "$out/provider.o"
cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -pthread "$@" \
    -I"$include" -I"$code/../../../include" -c "$code/../v03/archived_owner.c" -o "$out/archived_owner.o"

sha256sum "$include/xpu/defs.h" "$include/xpu/runtime.h" "$sdk" "$out/provider.o" "$out/archived_owner.o"
readelf -h "$out/provider.o" "$out/archived_owner.o" "$sdk"
readelf -n "$sdk"
readelf --dyn-syms --wide "$sdk" > "$out/xre-exports"
nm -u "$out/provider.o" "$out/archived_owner.o" | awk '$NF ~ /^xpu_/ {print $NF}' | sort -u > "$out/xre-imports"
cat > "$out/expected-imports" <<'EOF'
xpu_create_cl_func
xpu_current_device
xpu_device_get_attr
xpu_free
xpu_launch_argument_set
xpu_launch_async
xpu_launch_config
xpu_malloc
xpu_memcpy
xpu_set_device
xpu_stream_create
xpu_stream_destroy
xpu_wait
EOF
if [ "${K2RT_ENABLE_SDNN_BIND:-0}" = 1 ]; then
    printf '%s\n' xpu_create_sd_func >> "$out/expected-imports"
    LC_ALL=C sort -o "$out/expected-imports" "$out/expected-imports"
fi
cmp "$out/expected-imports" "$out/xre-imports"
while IFS= read -r symbol; do
    awk -v symbol="$symbol" '$4=="FUNC" && $7!="UND" && $8==symbol {print; found=1}
        END {if (!found) exit 1}' "$out/xre-exports"
done < "$out/xre-imports"
echo K2RT_V04_XRE_COMPILE_PASS_NO_LINK_OR_SDK_CALLS
