#!/usr/bin/env bash
# Build a physically separate CLI. Never invoke on an SDK device here.
set -euo pipefail
images=$(realpath "$1")
xre=$(realpath "$2")
runtime=$(realpath "$3")
mkdir -p "$4"
out=$(realpath "$4")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
printf '%s  %s\n' a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5 "$xre/include/xpu/runtime.h" | sha256sum -c -
printf '%s  %s\n' 9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0 "$xre/so/libxpurt.so" | sha256sum -c -
python3 tensor/mac/prepare.py "$images" "$tmp/mac_image.h"
python3 tensor/mac/transfer.py "$images" --write "$out/reference" > "$out/expected.json"
cp "$runtime/libk2rt.so" "$out/"
cc=(gcc -std=c11 -Wall -Wextra -Werror -O2 -ffunction-sections -fdata-sections -Iinclude -Ibackends/kl1 -I"$tmp" -isystem "$xre/include")
wrap=()
for name in malloc free set_device stream_create stream_destroy memcpy wait; do
    wrap+=("-Wl,--wrap=xpu_$name")
done
"${cc[@]}" -DK2RT_COPY_ONLY=1 tensor/mac/transfer.c backends/kl1/xre.c tools/kl1/trace.c \
    "${wrap[@]}" -Wl,--gc-sections -L"$out" -lk2rt -L"$xre/so" -lxpurt -pthread \
    -Wl,-rpath,'$ORIGIN' -Wl,-z,defs -o "$out/sdnn-transfer"
sha256sum "$out/sdnn-transfer" "$out/libk2rt.so" tensor/mac/{transfer.c,transfer.py,build_transfer.sh,mock_copy.c} backends/kl1/xre.c
readelf -d "$out/sdnn-transfer" | grep -E 'NEEDED|RUNPATH'
nm -D --undefined-only "$out/sdnn-transfer" | awk '$2~/^xpu_/{print $2}' | LC_ALL=C sort > "$out/xre-imports.txt"
printf '%s\n' xpu_current_device xpu_device_get_attr xpu_free xpu_malloc xpu_memcpy xpu_set_device xpu_stream_create xpu_stream_destroy xpu_wait | diff -u - "$out/xre-imports.txt"
"${cc[@]}" -fPIC tensor/mac/mock_copy.c -shared -Wl,-z,defs -Wl,-soname,libxpurt.so.1 -o "$tmp/libxpurt.so.1"
export LD_LIBRARY_PATH="$tmp:$out"
ldd "$out/sdnn-transfer" | tee "$out/mock.ldd"
grep -Fq "libxpurt.so.1 => $tmp/libxpurt.so.1 " "$out/mock.ldd"
grep -Fq "libk2rt.so => $out/libk2rt.so " "$out/mock.ldd"
for mode in ok guard tail payload alloc release upload wait download; do
    mkdir -p "$out/mock/$mode"
    cd "$out/mock/$mode"
    rc=0
    COPY_FAULT="$mode" "$out/sdnn-transfer" --transfer-only >stdout 2>stderr || rc=$?
    echo "$mode rc=$rc"
    if [[ $mode == ok ]]; then
        test "$rc" = 0
        python3 "$root/tensor/mac/transfer.py" "$images" --check . > verified.json
    else
        test "$rc" = 4
        test ! -e roundtrip.bin
    fi
done
