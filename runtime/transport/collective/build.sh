#!/usr/bin/env bash
# Run from the K2RT root. Argument 2 is the directory containing the
# installed, unchanged tensor DSO. Optional argument 3 enables mock tests.
set -euo pipefail
out=$(realpath -m "$1")
base=$(realpath "$2")
src=runtime/transport/collective
mkdir -p "$out/bin" "$out/include"
flags=(-std=c++17 -Wall -Wextra -Werror -O3 -fno-fast-math -ffp-contract=off -Iinclude -pthread)
link=(-L"$base" -lk2rt_tensor -Wl,-rpath,'$ORIGIN',-rpath-link,"$base",-z,defs,-z,now)
g++ "${flags[@]}" -fPIC -shared "$src/collective.cpp" "${link[@]}" -o "$out/bin/libk2rt_collective.so"
g++ "${flags[@]}" "$src/check.cpp" -L"$out/bin" -lk2rt_collective "${link[@]}" -o "$out/bin/k2rt-collective-check"
cp include/k2rt_collective.h "$out/include/"
LD_LIBRARY_PATH="$out/bin:$base" ldd -r "$out/bin/k2rt-collective-check" | tee "$out/dependencies.log"
if grep -Eq 'not found|undefined symbol' "$out/dependencies.log"; then exit 1; fi
sha256sum "$base/"{libk2rt.so,libk2rt_tensor.so,k2rt-tensor-worker} "$out/bin/"* "$out/include/"* \
    "$src/"*.{cpp,py,sh} include/k2rt{,_tensor,_tensor_pool,_redistribute}.h >"$out/hashes.log"
if [[ $# == 3 ]]; then
    mock=$(realpath "$3")
    for f in libk2rt.so libk2rt_tensor.so;do cmp "$base/$f" "$mock/$f";done
    # Never execute a worker from the release tree in this build script.
    mkdir -p "$out/mock"
    cp "$out/bin/"* "$mock/"{libk2rt.so,libk2rt_tensor.so,k2rt-tensor-worker,k2rt-tensor-check,k2rt-move-check} "$out/mock/"
    if ! grep -aFq 'MOCK free' "$out/mock/k2rt-tensor-worker" ||
       grep -aFq 'libxpurt.so' "$out/mock/k2rt-tensor-worker"; then exit 2; fi
    # Trigger two additional errors exactly at the arithmetic stage.
    mkdir -p "$out/injected"
    cp "$out/mock/"{libk2rt*.so,k2rt-collective-check} "$out/injected/"
    g++ "${flags[@]}" -DK2RT_TEST_WORKER -DK2RT_WITH_TENSOR \
        -I"$src/mock" -Iruntime/pool_compute/mock \
        runtime/resident/worker.cpp runtime/pool_compute/kl1.cpp \
        -L"$base" -lk2rt -Wl,-rpath,'$ORIGIN',-z,defs,-z,now -o "$out/injected/k2rt-tensor-worker"
    sha256sum "$out/mock/"* "$out/injected/"* "$src/mock/xpu/xdnn.h" >"$out/mock-hashes.log"
    unset LD_LIBRARY_PATH
    python3 -B "$src/verify.py" "$out"
fi
