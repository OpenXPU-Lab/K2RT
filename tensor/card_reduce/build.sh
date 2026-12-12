#!/usr/bin/env bash
# Offline only. Link the production SDK without executing a device workload.
set -euo pipefail
out=$(realpath -m "$1")
sdk=$(realpath "$2")
runtime=$(realpath "$3")
here=tensor/card_reduce
mkdir -p "$out/bin" "$out/mock"
cp "$runtime" "$out/bin/libk2rt.so"
flags=(-std=c++17 -Wall -Wextra -Werror -O2 -ffp-contract=off -Iinclude)
objects=("$here/card.cpp" "$here/worker.cpp")
libs=(-L"$out/bin" -lk2rt -l:libcrypto.so.3 -Wl,-rpath,'$ORIGIN' -Wl,-z,defs)
device=(-isystem "$sdk/xtcl/include" -L"$sdk/xre" -l:libxpurt.so.1 -L"$sdk/xtcl/so" -lxpuapi)
g++ "${flags[@]}" "${objects[@]}" "$here/capacity.cpp" "${libs[@]}" "${device[@]}" -o "$out/bin/k2rt-capacity"
g++ "${flags[@]}" -DK2RT_GRAPH_CLI "${objects[@]}" "$here/capacity.cpp" "${libs[@]}" "${device[@]}" -o "$out/bin/k2rt-capacity-graph"
g++ "${flags[@]}" -shared -fPIC "${objects[@]}" "${libs[@]}" "${device[@]}" -o "$out/bin/libk2rt_reduce.so"
export LD_LIBRARY_PATH="$out/bin:$sdk/xre:$sdk/xtcl/so"
ldd -r "$out/bin/k2rt-capacity-graph" "$out/bin/k2rt-capacity" "$out/bin/libk2rt_reduce.so" | tee "$out/dependencies.log"
if grep -Eq 'not found|undefined symbol' "$out/dependencies.log"; then exit 1; fi
sha256sum "$out/bin/"* "$sdk/xre/libxpurt.so.1" "$sdk/xtcl/so/libxpuapi.so" \
    "$sdk/xtcl/include/xpu/"{runtime.h,xdnn.h,refactor/math.h,refactor/context/newcontext.h} \
    runtime/admission/gate.h include/{k2rt,k2rt_buffer,k2rt_card_plan,k2rt_card_reduce}.h \
    "$here/"{build.sh,private.h,internal/owner.h,internal/children.h,card.cpp,worker.cpp,capacity.cpp} | tee "$out/hashes.log"
