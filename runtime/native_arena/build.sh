#!/usr/bin/env bash
set -euo pipefail
out=$(realpath -m "$1")
sdk=$(realpath "$2")
rust=$(realpath "$3")
mkdir -p "$out/bin"
cp "$rust" "$out/bin/libk2rt.so"
here=runtime/native_arena
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -pthread -Iinclude)
link=(-L"$out/bin" -Wl,-rpath,'$ORIGIN',-z,now,-z,defs)
g++ "${flags[@]}" -fPIC -shared "$here/arena.cpp" "$here/kl1.cpp" -isystem "$sdk/xtcl/include" \
  "${link[@]}" -lk2rt -L"$sdk/xre" -l:libxpurt.so.1 -o "$out/bin/libk2rt_native_arena.so"
g++ "${flags[@]}" "$here/test.cpp" "$here/arena.cpp" "${link[@]}" -lk2rt -o "$out/check"
LD_LIBRARY_PATH="$out/bin" "$out/check"
LD_LIBRARY_PATH="$out/bin:$sdk/xre" ldd -r "$out/bin/libk2rt_native_arena.so" > "$out/ldd.log"
if grep -Eq 'not found|undefined symbol' "$out/ldd.log"; then cat "$out/ldd.log"; exit 1; fi
sha256sum "$out/bin/"* "$here/"*.cpp include/k2rt_native_arena.h
