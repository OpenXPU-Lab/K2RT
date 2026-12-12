#!/bin/bash
# Usage from src: bash examples/bonsai/device/build.sh "$OUT" "$RESIDENT/bin"
set -euo pipefail
out=$(realpath -m "$1")
bin=$(realpath "$2")
mkdir "$out"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -Iinclude examples/bonsai/device/component.cpp \
    -L"$bin" -Wl,-rpath-link,"$bin" -lk2rt_tensor -o "$out/component"
sha256sum "$bin"/{libk2rt.so,libk2rt_tensor.so,k2rt-tensor-worker} "$out/component" \
    include/k2rt{,_tensor}.h runtime/kv_cache/{paged,resident}.hpp examples/bonsai/device/* > "$out/component.sha256"
python3 -B examples/bonsai/device/prepare.py "$out/generated" tensor --tensor "$bin"
bash "$out/generated/build.sh" "$out/full"
