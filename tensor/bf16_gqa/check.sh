#!/usr/bin/env bash
# From the K2RT source root. This build links only the existing Rust owner.
set -euo pipefail
runtime=$(realpath "$1")
out=$(realpath "$2")
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -Iinclude)
g++ "${flags[@]}" -pthread tensor/bf16_gqa/{kv,check}.cpp -L"$runtime" -lk2rt -Wl,-rpath,"$runtime",-z,now -o "$temp/check-kv"
g++ "${flags[@]}" tensor/bf16_gqa/check_kernel.cpp -o "$temp/check-kernel"
ldd -r "$temp/check-kv" > "$out/owner.ldd"
ldd -r "$temp/check-kernel" > "$out/replay.ldd"
grep -F "libk2rt.so => $runtime/libk2rt.so " "$out/owner.ldd"
if grep -Eq 'libxpu|not found|undefined symbol' "$out/owner.ldd" "$out/replay.ldd"; then exit 1; fi
sha256sum "$temp/"{check-kv,check-kernel} "$runtime/libk2rt.so" tensor/bf16_gqa/* > "$out/inputs.sha256"
"$temp/check-kv"
"$temp/check-kernel"
