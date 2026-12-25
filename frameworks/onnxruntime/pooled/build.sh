#!/bin/bash
# Run from the root of K2RT. The SDK and ORT headers stay external.
set -euo pipefail
ort=$(realpath "$1")
rt=$(realpath "$2")
sdk=$(realpath "$3")
out=$(realpath -m "$4")
here=frameworks/onnxruntime/pooled
mkdir -p "$out/release" "$out/mock"
printf '%s  %s\n' 71125e66180a991d65c9bdbad4aa20daaa1f7a48c7a5c0fa5f18f250ac839a02 "$ort/onnxruntime_c_api.h" \
    b92778f50c36ecdf53d0344e0129a78b306afed653f81bba8a9597e3e6e9546f "$ort/onnxruntime_ep_c_api.h" \
    3cbfa32aa07b8fa3a93e313d4ab40afe9631e5ce11e4041e0f19243237a588bf "$rt/libk2rt.so" | sha256sum -c -
cp "$rt/libk2rt.so" "$here/"{convert.py,check.py,run.sh} "$out/release"
flags=(-std=c++17 -Wall -Wextra -Werror -O2 -fPIC -shared -pthread -ffp-contract=off -Iinclude -isystem "$ort"
       "$here/plugin.cpp" runtime/pool_compute/kl1.cpp -L"$rt" -lk2rt -Wl,-z,defs -Wl,-rpath,'$ORIGIN')
g++ "${flags[@]}" -Iruntime/pool_compute/mock -o "$out/mock/plugin.so"
g++ "${flags[@]}" -isystem "$sdk/xtcl/include" -L"$sdk/xre" -l:libxpurt.so.1 -L"$sdk/xtcl/so" -lxpuapi \
    -o "$out/release/libk2rt-ort-pool.so"
export LD_LIBRARY_PATH="$sdk/xre:$sdk/xtcl/so:$out/release"
ldd -r "$out/release/libk2rt-ort-pool.so" | tee "$out/dependencies.log"
if grep -Eq 'not found|undefined symbol' "$out/dependencies.log"; then exit 1; fi
sha256sum "$out/release/"*.so "$here/"{*.cpp,*.hpp,*.py,*.sh} runtime/pool_compute/kl1.cpp \
    include/k2rt*.h tensor/xdnn/int8_fc.h "$sdk/xre/libxpurt.so.1" "$sdk/xtcl/so/libxpuapi.so" | tee "$out/build.sha256"
