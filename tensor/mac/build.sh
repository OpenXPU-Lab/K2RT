#!/bin/bash
# Run from the package root. Requires a private local SDK with include/ and so/.
set -euo pipefail
out=$(realpath "$1")
xre=$(realpath "$2")
runtime=$(realpath "$3")
printf '%s  %s\n' a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5 "$xre/include/xpu/runtime.h" | sha256sum -c -
printf '%s  %s\n' 9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0 "$xre/so/libxpurt.so" | sha256sum -c -
python3 tensor/mac/prepare.py "$out" "$out/mac_image.h"
cc=(gcc -std=c11 -Wall -Wextra -Werror -Iinclude -Ibackends/kl1 -I"$out" -isystem "$xre/include" -O2 -fPIC)
src=(tensor/mac/mac.c backends/kl1/xre.c)
"${cc[@]}" "${src[@]}" tensor/mac/control.c -L"$runtime" -lk2rt -pthread -o "$out/mac-control"
LD_LIBRARY_PATH="$runtime" "$out/mac-control"
"${cc[@]}" "${src[@]}" -L"$runtime" -lk2rt -L"$xre/so" -lxpurt -pthread \
  -shared -Wl,-z,defs -Wl,-rpath,'$ORIGIN' -o "$out/libk2rt-mac.so"
sha256sum "$runtime/libk2rt.so" "$out/libk2rt-mac.so" "$out/mac-control" tensor/mac/*.{py,c,h,sh} backends/kl1/xre.c
readelf -d "$out/libk2rt-mac.so" | grep NEEDED
