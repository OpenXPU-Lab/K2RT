#!/usr/bin/env bash
# Offline host tests + real KL1 linkage. This never invokes a real device.
set -euo pipefail
out=$(realpath -m "$1")
sdk=$(realpath "$2")
here=runtime/pool_compute
root=$PWD
mkdir -p "$out/bin" "$out/mock"
sh runtime/check.sh "$out/regression"
cp "$out/regression/libk2rt.so" "$out/bin/"
flags=(-Wall -Wextra -Werror -O2 -Iinclude -L"$out/bin" -lk2rt)
export LD_LIBRARY_PATH="$out/bin"
for test in runtime/pool/client.c "$here/client.c"; do
    cc -std=c11 "$test" "${flags[@]}" -o "$out/mock/$(basename "$(dirname "$test")")-client"
    "$out/mock/$(basename "$(dirname "$test")")-client"
done
app=(-std=c++17 -ffp-contract=off "$here/worker.cpp" "$here/kl1.cpp" "${flags[@]}" -pthread)
g++ "${app[@]}" -I"$here/mock" -o "$out/mock/mock-fc"
(cd "$out/mock" && python3 -B "$root/$here/check.py" ./mock-fc)
g++ "${app[@]}" -isystem "$sdk/xtcl/include" -L"$sdk/xre" -l:libxpurt.so.1 \
    -L"$sdk/xtcl/so" -lxpuapi -Wl,-rpath,'$ORIGIN' -o "$out/bin/k2rt-pool-fc"
export LD_LIBRARY_PATH="$sdk/xre:$sdk/xtcl/so:$out/bin"
ldd -r "$out/bin/k2rt-pool-fc" | tee "$out/dependencies.log"
if grep -Eq 'not found|undefined symbol' "$out/dependencies.log"; then exit 1; fi
nm -D -C "$out/bin/k2rt-pool-fc" | grep -E 'fc_fusion|xpu_wait|k2rt_pool_'
sha256sum "$out/bin/"* "$sdk/xre/libxpurt.so.1" "$sdk/xtcl/so/libxpuapi.so" \
    "$sdk/xtcl/include/xpu/"{runtime.h,xdnn.h,refactor/context/newcontext.h} \
    runtime/*.rs include/k2rt*.h tensor/xdnn/int8_fc.h "$here/"*.{sh,h,c,cpp,py} "$here/mock/xpu/"*.h \
    | tee "$out/hashes.log"
