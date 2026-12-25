#!/bin/bash
# Run from package root. Keep the ORT headers and K2RT libraries external.
set -euo pipefail
headers=$(realpath "$1")
libs=$(realpath "$2")
mkdir -p "$3"
out=$(realpath "$3")
printf '%s  %s\n' 71125e66180a991d65c9bdbad4aa20daaa1f7a48c7a5c0fa5f18f250ac839a02 "$headers/onnxruntime_c_api.h" | sha256sum -c -
printf '%s  %s\n' b92778f50c36ecdf53d0344e0129a78b306afed653f81bba8a9597e3e6e9546f "$headers/onnxruntime_ep_c_api.h" | sha256sum -c -
gcc -std=c11 -O2 -Wall -Wextra -Werror -fPIC -pthread -shared -Wl,-z,defs \
    -isystem "$headers" -Iinclude -Ibackends/kl1 frameworks/onnxruntime/quant.c \
    -L"$libs" -lk2rt-kl1 -Wl,-rpath,'$ORIGIN' -o "$out/libk2rt-ort.so"
nm -D --defined-only "$out/libk2rt-ort.so" | grep ' T RegisterCustomOps$'
readelf -d "$out/libk2rt-ort.so" | grep -E 'NEEDED|RUNPATH'
sha256sum "$out/libk2rt-ort.so" "$libs/libk2rt-kl1.so" "$libs/libk2rt.so" frameworks/onnxruntime/{quant.c,check.py,build.sh}
