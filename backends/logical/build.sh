#!/usr/bin/env bash
# From K2RT root. Linux x86_64, glibc >=2.34. Real SDK link only, no device.
set -euo pipefail
out=$(realpath -m "$1")
sdk=$(realpath "$2")
here=backends/logical
mkdir -p "$out/bin" "$out/mock"
rustc -vV
g++ --version | head -1
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$out/target}"
cargo build --offline --release --locked
cp "$CARGO_TARGET_DIR/release/libk2rt.so" "$out/bin/"
api=(-std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -pthread -Iinclude)
libs=(-L"$out/bin" -lk2rt -Wl,-rpath,'$ORIGIN',-z,now,-z,defs)
g++ "${api[@]}" -fPIC -shared "$here/card.cpp" backends/logical_batch/card.cpp "${libs[@]}" -ldl -o "$out/bin/libk2rt_card.so"
g++ "${api[@]}" tests/conformance/logical_batch/bench.cpp -L"$out/bin" -lk2rt_card -l:libcrypto.so.3 -Wl,-rpath,'$ORIGIN',-z,now,-z,defs -o "$out/bin/k2rt-batch-bench"
g++ "${api[@]}" tests/conformance/logical_fc/bench.cpp -L"$out/bin" -lk2rt_card -Wl,-rpath,'$ORIGIN',-z,now,-z,defs -o "$out/bin/k2rt-card-bench"
worker=(-DK2RT_POOL_PHYSICAL_RANK "$here/worker.cpp" runtime/pool_compute/kl1.cpp)
g++ "${api[@]}" "${worker[@]}" "${libs[@]}" -isystem "$sdk/xtcl/include" -L"$sdk/xre" -l:libxpurt.so.1 -L"$sdk/xtcl/so" -lxpuapi -o "$out/bin/k2rt-card-worker"
export LD_LIBRARY_PATH="$sdk/xre:$sdk/xtcl/so"
ldd -r "$out/bin/k2rt-card-worker" | tee "$out/dependencies.log"
ldd -r "$out/bin/k2rt-card-bench" | tee -a "$out/dependencies.log"
ldd -r "$out/bin/k2rt-batch-bench" | tee -a "$out/dependencies.log"
if grep -Eq 'not found|undefined symbol' "$out/dependencies.log"; then exit 1; fi
nm -D -C "$out/bin/k2rt-card-worker" | grep -E 'fc_fusion|xpu_wait|k2rt_pool_'
sha256sum "$out/bin/"* "$sdk/xre/libxpurt.so.1" "$sdk/xtcl/so/libxpuapi.so" \
  "$sdk/xtcl/include/xpu/"{runtime.h,xdnn.h,refactor/context/newcontext.h} \
  runtime/*.rs runtime/card/*.rs include/k2rt*.h runtime/pool_compute/{kl1.cpp,provider.h} \
  runtime/admission/gate.h backends/kl1/xre_rank.h tensor/xdnn/int8_fc.h tests/conformance/logical_fc/{bench.cpp,fixture.hpp} "$here/"*.{cpp,h,hpp,sh} \
  backends/logical_batch/*.{cpp,hpp,sh} tests/conformance/logical_batch/*.{cpp,py} runtime/pool_compute/mock/xpu/*.h \
  | tee "$out/hashes.log"
unset LD_LIBRARY_PATH
cp "$out/bin/"{libk2rt.so,libk2rt_card.so,k2rt-card-bench,k2rt-batch-bench} "$out/mock/"
g++ "${api[@]}" "${worker[@]}" "${libs[@]}" -DK2RT_TEST_WORKER -Iruntime/pool_compute/mock -o "$out/mock/k2rt-card-worker"
bash "$here/negative.sh" "$out"
cd "$out/mock"
for args in "audit 32 256 128 split_n 0" "single 32 256 128 split_n 1" \
            "device 64 384 128 split_m 3" "host 64 384 128 split_n 3" \
            "host 32 128 128 auto 3" "device 32 256 128 auto 3 45000"; do
    mkdir "$args"
    (cd "$args"; ../k2rt-card-bench $args)
done
echo "PASS mock suite"
