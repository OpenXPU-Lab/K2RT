#!/bin/bash
# From the K2RT source root. The GGML grid table source is external.
set -euo pipefail
h=$(realpath "$1")
out=$2
printf '%s  %s\n' 0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c "$h" | sha256sum --check --strict
test "$(basename "$h")" = ggml-common.h
mkdir -p "$out"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -shared -ffp-contract=off \
    -I"$(dirname "$h")" -Wl,-z,defs tensor/iq_grouped/iq_grouped.cpp -o "$out/libk2rt_iq_grouped.so"
sha256sum "$out/libk2rt_iq_grouped.so" tensor/iq_grouped/iq_grouped.{h,cpp}
