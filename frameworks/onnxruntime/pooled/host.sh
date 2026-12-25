#!/bin/bash
# CPU-only framework validation after build.sh. Never loads the real device plugin.
set -euo pipefail
umask 077
out=$(realpath "$1")
archive=$(realpath "$2")
here="$PWD/frameworks/onnxruntime/pooled"
export LD_LIBRARY_PATH="$out/release"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mock="$out/mock/plugin.so"
deps=$(ldd -r "$mock")
echo "$deps"
grep -Fq "libk2rt.so => $out/release/libk2rt.so " <<<"$deps"
if grep -Eq 'not found|undefined symbol|libxpurt|libxpuapi' <<<"$deps"; then exit 1; fi
work=$(mktemp -d "$out/host-XXXXXXXX")
python3 -Bs "$here/train.py" "$archive" "$work/model"
cmp "$work/model/model.onnx" "$out/release/model.onnx"
cmp "$work/model/input.bin" "$out/release/input.bin"
python3 -Bs "$here/test_convert.py"
python3 -Bs "$here/test_plugin.py" "$mock"
for fault in weight guard wait submit copy free stream; do
    K2RT_MOCK_FAIL=$fault python3 -Bs "$here/test_plugin.py" "$mock"
done
for stage in audit single run; do
    mkdir "$work/$stage"
    (cd "$work/$stage"; python3 -Bs "$out/release/check.py" "$out/release" "$mock" 1 "$stage")
    python3 -Bs "$here/verify.py" "$work/$stage" "$stage"
done
python3 -Bs "$here/test_verify.py" "$work/run"
mkdir "$work/wrong"
if (cd "$work/wrong"; K2RT_MOCK_FAIL=output python3 -Bs "$out/release/check.py" "$out/release" "$mock" 1 single >out.log 2>&1); then
    echo 'incorrect projection escaped the independent oracle' >&2; exit 1
fi
grep -Fq 'inconsistent projection' "$work/wrong/out.log"
test ! -f "$work/wrong/receipt.json"
echo 'PASS wrong integer output rejected, full graph replay and frozen training'
