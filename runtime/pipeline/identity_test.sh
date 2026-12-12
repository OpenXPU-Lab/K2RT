#!/usr/bin/env bash
# Production linkage, no device calls. Use the same SDK and output as build.sh.
set -euo pipefail
out=$(realpath "$1")
sdk=$(realpath "$2")
export LD_LIBRARY_PATH="$out/bin:$sdk/xre:$sdk/xtcl/so"
g++ -std=c++17 -O2 -Wall -Wextra -Werror runtime/pipeline/identity_test.cpp "$out/pipeline.o" \
    -L"$out/bin" -lk2rt -l:libcrypto.so.3 -L"$sdk/xre" -l:libxpurt.so.1 -L"$sdk/xtcl/so" -lxpuapi \
    -o "$out/mock/identity_test"
mapfile -t hashes < <(head -n3 "$out/sources.log" | cut -d' ' -f1)
"$out/mock/identity_test" "${hashes[@]}"
sha256sum runtime/pipeline/identity_test.{sh,cpp}
