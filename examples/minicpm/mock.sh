#!/bin/bash
set -euo pipefail
out=$(realpath "$1")
g++ -fPIC -shared -std=c++17 -O2 -mf16c -Wall -Wextra -Werror -ffp-contract=off -DK2RT_WITH_W8A16 \
  -Iinclude -Iruntime/pool_compute/mock -include tensor/xdnn/w8a16/mock.hpp \
  runtime/pool_compute/kl1.cpp tensor/xdnn/w8a16/session.cpp examples/minicpm/vllm.cpp \
  -L"$out" -lk2rt -pthread -Wl,-rpath,'$ORIGIN' -Wl,-z,defs -o "$out/libmock.so"
K2RT_W8_TRACE=1 python3 -B examples/minicpm/check.py "$out/libmock.so" --pd 1 --mock
for fault in submit wait copy free; do
  log="$out/mock-$fault.log"
  if K2RT_MOCK_FAIL="$fault" python3 -B examples/minicpm/check.py "$out/libmock.so" --pd 1 --mock >"$log" 2>&1; then exit 1; fi
  grep -q 'RuntimeError: backend status' "$log"
  if [ "$fault" != free ] && grep -q 'MOCK free' "$log"; then exit 1; fi
  printf 'fault rejected %s\n' "$fault"
done
