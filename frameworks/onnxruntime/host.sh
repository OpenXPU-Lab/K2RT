#!/bin/bash
# Host-only test with real ORT, IREE and K2RT. The SDK substitute stays in scratch.
set -euo pipefail
libs=$(realpath "$1")
sdk=$(realpath "$2")
out=$(realpath "$3")
tmp=$(mktemp -d)
tests=$PWD/tools/kl1/tests
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in 1 2; do
    python3 -B -c "import sys;sys.path.insert(0,'tools/kl1');import lower;print(lower.arithmetic($i).replace('internal void @qproject','void @q$i'))" > "$tmp/q$i.ll"
    clang -O2 -fPIC -Wno-override-module -c "$tmp/q$i.ll" -o "$tmp/q$i.o"
done
gcc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -isystem "$sdk" -I"$libs" -shared \
    "$tests/mock_xre.c" "$tmp/q1.o" "$tmp/q2.o" -Wl,-z,defs -Wl,-soname,libxpurt.so.1 -o "$tmp/libxpurt.so.1"
export LD_LIBRARY_PATH="$tmp:$libs"
plugin="$out/libk2rt-ort.so"
deps=$(ldd "$plugin")
echo "$deps"
grep -Fq "libxpurt.so.1 => $tmp/libxpurt.so.1 " <<< "$deps"
grep -Fq "libk2rt.so => $libs/libk2rt.so " <<< "$deps"
grep -Fq "libk2rt-kl1.so => $libs/libk2rt-kl1.so " <<< "$deps"
export K2RT_HOST_MOCK="$tmp/libxpurt.so.1"
python3 -Bs frameworks/onnxruntime/check.py host "$plugin" examples/digits/fixture "$out/host"
K2RT_TEST_FAULT=first-arg python3 -Bs frameworks/onnxruntime/check.py host-errors "$plugin" examples/digits/fixture "$out/host-errors"
sha256sum "$out/host/"*.onnx "$out/host/results.json"
