#!/bin/bash
# CPU-only checks of packing, range validation and result construction.
set -euo pipefail
out=$(mktemp -d)
common=(gcc -std=c11 -Wall -Wextra -Werror -O2 -fsanitize=undefined -fno-sanitize-recover=all
        -Iinclude -Ibackends/kl1 tensor/matmul_integer.c tensor/control.c)
"${common[@]}" -o "$out/control"
"$out/control"
"${common[@]}" -DK2RT_TEST_ONNX tensor/onnx_case.c -o "$out/onnx"
for route in native hal; do
    "$out/onnx" "$route" "$out/$route.bin"
    tail -c 32 tensor/onnx/output_0.pb | cmp - "$out/$route.bin"
done
sha256sum tensor/*.c tensor/*.h "$out/"*.bin tensor/onnx/*.pb
