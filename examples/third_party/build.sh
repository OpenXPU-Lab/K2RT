#!/usr/bin/env bash
# Usage: bash build.sh OUT [libk2rt-kl1.so|libk2rt-kl1-trace.so]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=$(realpath "$1")
lib=${2:-libk2rt-kl1.so}
case "$lib" in libk2rt-kl1.so|libk2rt-kl1-trace.so) ;; *) exit 2 ;; esac
cc -std=c11 -O2 -Werror -Wall -Wextra -I"$root/include" -I"$root/backends/kl1" -I"$root/tensor" \
   "$here/sine.c" "$root/tensor/matmul_integer.c" -L"$out" -Wl,-rpath,'$ORIGIN' \
   -Wl,-rpath-link,"$out" -l:"$lib" -o "$out/sine"
sha256sum "$here/sine.c" "$here/sine_data.h" "$root/tensor/matmul_integer.c" "$root/tensor/requantize.h" "$out/sine" "$out/$lib"
