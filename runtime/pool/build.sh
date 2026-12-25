#!/bin/bash
# Run from the K2RT root with an offline Rust 1.85+ toolchain and KL1 SDK.
set -euo pipefail
mkdir -p "$1/bin" "$1/mock"
out=$(realpath "$1")
sdk=$(realpath "$2")
rustc -Vv
cc --version | head -1
rustc --edition=2021 -D warnings --cfg 'feature="dispatch"' -O --crate-type=cdylib \
    --crate-name=k2rt runtime/lib.rs -o "$out/bin/libk2rt.so"
flags=(-std=c11 -Wall -Wextra -Werror -O2 -Iinclude -Ibackends/kl1 -isystem "$sdk/xtcl/include")
wrap=()
for op in set_device current_device stream_create malloc memcpy wait free stream_destroy; do
    wrap+=("-Wl,--wrap=xpu_$op")
done
cc "${flags[@]}" -DK2RT_COPY_ONLY -DK2RT_RANK_BUFFERS backends/kl1/xre.c \
    runtime/pool/worker.c runtime/rank/trace.c "${wrap[@]}" -L"$out/bin" -lk2rt \
    -L"$sdk/xre" -l:libxpurt.so.1 -pthread -Wl,-rpath,'$ORIGIN' -o "$out/bin/k2rt-pool"
cc "${flags[@]}" -shared -fPIC runtime/pool/mock.c -Wl,-soname,libxpurt.so.1 -Wl,-z,defs \
    -o "$out/mock/libxpurt.so.1"
sha256sum "$out"/bin/{libk2rt.so,k2rt-pool} "$out/mock/libxpurt.so.1" "$sdk/xre/libxpurt.so.1" \
    backends/kl1/{xre.c,xre_rank.h,kl1.h,internal.h} runtime/*.rs runtime/rank/{trace.c,mock_devices.h} include/k2rt*.h runtime/pool/*
LD_LIBRARY_PATH="$sdk/xre" ldd "$out/bin/k2rt-pool"
nm -D --undefined-only "$out/bin/k2rt-pool" | grep xpu_
if nm -D --undefined-only "$out/bin/k2rt-pool" | grep -E 'xpu_(launch|create_cl|peer)'; then exit 1; fi
export LD_LIBRARY_PATH="$out/mock:$out/bin"
ldd "$out/bin/k2rt-pool" | grep -F "libxpurt.so.1 => $out/mock/libxpurt.so.1 "
cc "${flags[@]}" runtime/pool/client.c -L"$out/bin" -lk2rt -o "$out/client"
"$out/client"
python3 -B runtime/pool/check.py "$out"
