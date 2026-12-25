#!/bin/bash
# Run inside the Linux SDK build environment, from K2RT root.
set -euo pipefail
mkdir -p "$1/bin" "$1/mock"
out=$(realpath "$1")
sdk=$(realpath "$2")
if [ "$#" -eq 3 ]; then
    cp "$3" "$out/bin/libk2rt.so"
else
    rustc --edition=2021 -D warnings --cfg 'feature="dispatch"' -O --crate-type=cdylib \
        --crate-name=k2rt runtime/lib.rs -o "$out/bin/libk2rt.so"
fi
flags=(-std=c11 -Wall -Wextra -Werror -O2 -Iinclude -Ibackends/kl1 -isystem "$sdk/xtcl/include")
wrap=()
for op in device_count device_list device_get_attr set_device stream_create malloc memcpy wait free stream_destroy; do
    wrap+=("-Wl,--wrap=xpu_$op")
done
cc "${flags[@]}" -DK2RT_COPY_ONLY -DK2RT_RANK_BUFFERS backends/kl1/xre.c \
    runtime/transport/worker.c runtime/transport/trace.c "${wrap[@]}" -L"$out/bin" -lk2rt \
    -L"$sdk/xre" -l:libxpurt.so.1 -pthread -Wl,-rpath,'$ORIGIN' -o "$out/bin/k2rt-transfer"
cc "${flags[@]}" -shared -fPIC runtime/pool/mock.c -Wl,-soname,libxpurt.so.1 -Wl,-z,defs \
    -o "$out/mock/libxpurt.so.1"
sha256sum "$out/bin/"* "$out/mock/libxpurt.so.1" "$sdk/xre/libxpurt.so.1" \
    backends/kl1/{xre.c,xre_rank.h,kl1.h,internal.h} runtime/rank/{trace.c,mock_devices.h} runtime/pool/mock.c include/k2rt*.h \
    runtime/transport/{README.md,build.sh,check.py,entry.sh,trace.c,transfer.py,worker.c}
LD_LIBRARY_PATH="$sdk/xre" ldd "$out/bin/k2rt-transfer"
nm -D --undefined-only "$out/bin/k2rt-transfer" | grep xpu_
if nm -D --undefined-only "$out/bin/k2rt-transfer" | grep -E 'xpu_(launch|create_cl|peer|memcpy_peer)|ioctl'; then exit 1; fi
export LD_LIBRARY_PATH="$out/mock:$out/bin"
ldd "$out/bin/k2rt-transfer" | grep -F "libxpurt.so.1 => $out/mock/libxpurt.so.1 "
python3 -B runtime/transport/check.py "$out"
