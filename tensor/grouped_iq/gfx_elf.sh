#!/bin/bash
set -euo pipefail
cd /out
for id in gfx p; do
    sha256sum /"$id"-lib*.so.0
    objcopy --dump-section .text="$id".text --dump-section .rodata="$id".rodata /"$id"-libllama.so.0 /tmp/llama-copy
    objdump -d -M intel --disassemble=quantize_row_q8_K /"$id"-libggml-cpu.so.0 > "$id".asm
    objdump -d -M intel --disassemble=quantize_row_q8_K_generic /"$id"-libggml-cpu.so.0 >> "$id".asm
    objdump -T /"$id"-libggml-cpu.so.0 | grep -E 'quantize_row_q8_K|ggml_get_type_traits_cpu'
done
cmp p.text gfx.text
python3 -BS - <<'PY'
from pathlib import Path
a,b=[Path(x+".rodata").read_bytes() for x in ("p","gfx")]
old=b"runs/qwen-p-01/qwen/llama-mmap.cpp\0\0\0"
new=b"runs/qwen-gfx-01/qwen/llama-mmap.cpp\0"
assert a.count(old)==b.count(new)==1 and a.replace(old,new)==b
print("libllama .text exact, .rodata differs only by embedded build path")
PY
sha256sum *.asm *.text *.rodata
grep -E 'vdiv|vmul|vround|vrcp|<quantize_row_q8_K' gfx.asm | head -n 18
