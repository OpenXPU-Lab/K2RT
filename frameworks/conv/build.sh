#!/usr/bin/env bash
# Host tests only. No accelerator execution.
set -euo pipefail
out=$(realpath -m "$1")
sdk=$(realpath "$2")
rust=$(realpath "$3")
here=frameworks/conv
pool=runtime/pool_compute
mkdir -p "$out/bin"
cp "$rust" "$out/bin/libk2rt.so"
export LD_LIBRARY_PATH="$out/bin"
flags=(-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -Iinclude "$here/conv.cpp" "$pool/kl1.cpp" -L"$out/bin" -lk2rt -pthread)
g++ "${flags[@]}" -I"$pool/mock" -o "$out/mock-conv"
python3 -B "$here/test_conv.py" "$out/mock-conv"
g++ "${flags[@]}" -isystem "$sdk/xtcl/include" -L"$sdk/xre" -l:libxpurt.so.1 \
    -L"$sdk/xtcl/so" -lxpuapi -Wl,-rpath,'$ORIGIN' -o "$out/bin/k2rt-conv"
export LD_LIBRARY_PATH="$sdk/xre:$sdk/xtcl/so:$out/bin"
ldd -r "$out/bin/k2rt-conv" | tee "$out/dependencies.log"
if grep -Eq 'not found|undefined symbol' "$out/dependencies.log"; then exit 1; fi
sha256sum "$out/bin/"* "$sdk/xre/libxpurt.so.1" "$sdk/xtcl/so/libxpuapi.so" \
    "$sdk/xtcl/include/xpu/"{runtime.h,xdnn.h,refactor/context/newcontext.h} \
    include/k2rt*.h tensor/xdnn/int8_fc.h "$pool/kl1.cpp" "$pool/provider.h" "$pool/mock/xpu/"*.h \
    "$here/"{build.sh,conv.cpp,test_conv.py} | tee "$out/hashes.log"
