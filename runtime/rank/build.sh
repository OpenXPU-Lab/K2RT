#!/bin/bash
# From the project root. Each deployment needs the built executable and
# its libk2rt.so only. mock/ is strictly for offline host checks.
set -euo pipefail
out=$(realpath "$1")
vendor=$(realpath "$2")
mkdir -p "$out/mock"
flags=(-std=c11 -Wall -Wextra -Werror -O2 -Iinclude -Ibackends/kl1 -isystem "$vendor/xtcl/include")
wrap=()
for op in device_count device_list device_get_attr set_device stream_create malloc memcpy wait free stream_destroy; do
    wrap+=("-Wl,--wrap=xpu_$op")
done
cc "${flags[@]}" -DK2RT_COPY_ONLY -DK2RT_RANK_BUFFERS backends/kl1/xre.c \
    runtime/rank/worker.c runtime/transport/trace.c "${wrap[@]}" -L"$out" -lk2rt -L"$vendor/xre" -l:libxpurt.so.1 \
    -pthread -Wl,-rpath,'$ORIGIN' -o "$out/k2rt-rank64"
cc "${flags[@]}" -shared -fPIC runtime/rank/mock.c -Wl,-soname,libxpurt.so.1 -Wl,-z,defs \
    -o "$out/mock/libxpurt.so.1"
sha256sum "$out"/{k2rt-rank64,libk2rt.so} "$out/mock/libxpurt.so.1" "$vendor/xre/libxpurt.so.1" \
    backends/kl1/{kl1.h,xre.c,xre_rank.h} runtime/rank/* runtime/transport/{trace.c,transfer.py} \
    tools/admission/allgather64.py
LD_LIBRARY_PATH="$vendor/xre" ldd "$out/k2rt-rank64"
nm -D --undefined-only "$out/k2rt-rank64" | grep xpu_
if nm -D --undefined-only "$out/k2rt-rank64" | grep -E 'xpu_(launch|create_cl|peer)'; then exit 1; fi
export LD_LIBRARY_PATH="$out/mock:$out"
ldd "$out/k2rt-rank64" | grep -F "libxpurt.so.1 => $out/mock/libxpurt.so.1 "
python3 -B runtime/rank/check.py "$out"
