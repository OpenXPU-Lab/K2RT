#!/usr/bin/env bash
set -euo pipefail
cd /src
source /src/tools/kl1/build_kernel.sh
init_kl1 "${1:?sdk archive}"
trap 'rm -r -- "$build_root"' EXIT
out="${2:?vendor raw image directory}"
for raw in "$out"/*.bin; do
    name=$(basename -- "$raw" .bin)
    printf '.text\n.incbin "%s"\n' "$raw" > "$build_root/$name.s"
    xt_build_tool llvm-mc --triple=xpu --filetype=obj "$build_root/$name.s" -o "$build_root/$name.o"
    xt_build_tool llvm-objdump -d "$build_root/$name.o" > "$out/$name.asm"
    sha256sum "$raw" "$out/$name.asm"
done
