#!/bin/bash
set -euo pipefail
out=$(realpath -m "$1")
mkdir -p "$out"
flags=()
case "${2:-default}" in
  default) ;;
  adjacent) flags+=(-DK2RT_CAPTURE_ADJACENT_W6=1) ;;
  *) exit 2 ;;
esac
g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared -pthread \
  "${flags[@]}" examples/minicpm/capture.cpp -l:libcrypto.so.3 -ldl -Wl,-z,defs -o "$out/libk2rt-capture.so"
ldd -r "$out/libk2rt-capture.so" | tee "$out/capture-ldd.log"
if grep -Eq 'not found|undefined symbol' "$out/capture-ldd.log"; then exit 1; fi
sha256sum "$out/libk2rt-capture.so" examples/minicpm/{capture.cpp,capture_batch.py,fixed_batch.py} | tee "$out/capture.sha256"
