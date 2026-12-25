#!/bin/bash
# From K2RT root, offline. Host jobs below only execute a mock worker.
set -euo pipefail
ort=$(realpath "$1")
executor=$(realpath "$2")
fixture=$(realpath "$3")
out=$(realpath -m "$4")
here=frameworks/onnxruntime/card
pool=frameworks/onnxruntime/pooled
mkdir -p "$out/release" "$out/mock"
printf '%s  %s\n' 71125e66180a991d65c9bdbad4aa20daaa1f7a48c7a5c0fa5f18f250ac839a02 "$ort/onnxruntime_c_api.h" \
    b92778f50c36ecdf53d0344e0129a78b306afed653f81bba8a9597e3e6e9546f "$ort/onnxruntime_ep_c_api.h" \
    68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2 "$fixture/input.bin" \
    1eabb01b5c78e42b80efbaa1ac8330732e9a6ae768cc47b2c89e0d1763a4d6b7 "$fixture/model.onnx" | sha256sum -c -
cp "$fixture/"{model.onnx,input.bin} "$pool/convert.py" "$here/"{check.py,telemetry.py,parallel.py,run.sh} "$out/release/"
for item in libk2rt.so libk2rt_card.so k2rt-card-worker; do
    cp "$executor/bin/$item" "$out/release/"
    cp "$executor/mock/$item" "$out/mock/"
done
grep -aq K2RT_MOCK_FAIL "$out/mock/k2rt-card-worker"
chmod +x "$out/"{release,mock}/k2rt-card-worker
g++ --version | head -1
g++ -std=c++17 -Wall -Wextra -Werror -O2 -fPIC -shared -pthread -ffp-contract=off -Iinclude -isystem "$ort" \
    "$here/plugin.cpp" -L"$out/release" -lk2rt_card -Wl,-z,defs -Wl,-rpath,'$ORIGIN' -o "$out/release/libk2rt-ort-card.so"
cp "$out/release/libk2rt-ort-card.so" "$out/mock/plugin.so"
ldd -r "$out/release/libk2rt-ort-card.so" | tee "$out/dependencies.log"
if grep -Eq 'not found|undefined symbol' "$out/dependencies.log"; then exit 1; fi
sha256sum "$here/"{*.cpp,*.hpp,*.py,*.sh} include/k2rt{,_card,_card_plan}.h include/k2rt_card_replicas.hpp "$pool/convert.py" "$out/mock/"* >"$out/build.sha256"
(cd "$out/release"; sha256sum * | tee "$out/release.sha256")
