#!/usr/bin/env bash
# Run from the K2RT root. Compiles the release, runs only isolated mocks.
set -euo pipefail
out=$(realpath -m "$1")
sdk=$(realpath "$2")
here=runtime/resident
mkdir -p "$out/bin" "$out/mock" "$out/include"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$out/target}"
rustc -vV
g++ --version | head -1
cargo test --release --locked --offline
cargo build --release --locked --offline
cp "$CARGO_TARGET_DIR/release/libk2rt.so" "$out/bin/"
cp include/k2rt*.h "$out/include/"
flags=(-std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -pthread -Iinclude)
link=(-L"$out/bin" -Wl,-rpath,'$ORIGIN',-z,now,-z,defs)
worker=("$here/worker.cpp" runtime/pool_compute/kl1.cpp -DK2RT_WITH_TENSOR)
g++ "${flags[@]}" -fPIC -shared "$here/card.cpp" "${link[@]}" -lk2rt -ldl -o "$out/bin/libk2rt_tensor.so"
g++ "${flags[@]}" "$here/check.cpp" "${link[@]}" -lk2rt_tensor -o "$out/bin/k2rt-tensor-check"
g++ "${flags[@]}" "$here/move_check.cpp" "${link[@]}" -lk2rt_tensor -o "$out/bin/k2rt-move-check"
g++ "${flags[@]}" "${worker[@]}" "${link[@]}" -lk2rt -isystem "$sdk/xtcl/include" \
  -L"$sdk/xre" -l:libxpurt.so.1 -L"$sdk/xtcl/so" -lxpuapi -o "$out/bin/k2rt-tensor-worker"
for exe in k2rt-tensor-worker k2rt-tensor-check; do
  LD_LIBRARY_PATH="$out/bin:$sdk/xre:$sdk/xtcl/so" ldd -r "$out/bin/$exe"
done | tee "$out/dependencies.log"
if grep -Eq 'not found|undefined symbol' "$out/dependencies.log"; then exit 1; fi
nm -D -C "$out/bin/k2rt-tensor-worker" | grep -E 'baidu::xpu::api::|xpu_wait|k2rt_' >"$out/dispatch.log"
cp "$out/bin/"{libk2rt_tensor.so,libk2rt.so,k2rt-tensor-check,k2rt-move-check} "$out/mock/"
g++ "${flags[@]}" "${worker[@]}" "${link[@]}" -lk2rt -DK2RT_TEST_WORKER \
  -I"$here/mock" -Iruntime/pool_compute/mock -o "$out/mock/k2rt-tensor-worker"
sha256sum "$out/bin/"* "$out/mock/"* "$out/include/"* \
  "$sdk/xre/libxpurt.so.1" "$sdk/xtcl/so/libxpuapi.so" \
  "$sdk/xtcl/include/xpu/"{runtime.h,xdnn.h,refactor/nn.h,refactor/nn_activation.h,refactor/math.h} \
  runtime/*.rs runtime/card/*.rs runtime/admission/gate.h backends/logical/*.{hpp,h} \
  runtime/pool_compute/{provider.h,kl1.cpp,mock/xpu/*.h} tensor/xdnn/int8_fc.h \
  "$here/"*.{cpp,hpp,inc,rs,py,sh} "$here/mock/xpu/xdnn.h" >"$out/hashes.log"
unset LD_LIBRARY_PATH
python3 -B "$here/verify.py" "$out"
"$out/mock/k2rt-move-check" verify > "$out/mock-move.log"
