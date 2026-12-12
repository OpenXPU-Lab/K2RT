#!/usr/bin/env bash
# From the source root. Only the Rust core is loaded. No SDK or device I/O.
set -euo pipefail
build=$(realpath "$1")
work=$(mktemp -d)
trap 'rm -f "$work/wait" "$work/admission"; rmdir "$work"' EXIT
flags=(-O2 -std=c++17 -pthread -Wall -Wextra -Werror -Iinclude)
g++ "${flags[@]}" runtime/native_arena/test_wait.cpp -o "$work/wait"
timeout 10 "$work/wait"
echo "PASS interprocess admission and timeout"
g++ "${flags[@]}" -I"$build/tree" examples/sd15/replicas/test_admission.cpp \
    runtime/native_arena/arena.cpp -L"$build/release" -lk2rt -o "$work/admission"
LD_LIBRARY_PATH="$build/release" timeout 10 "$work/admission"
