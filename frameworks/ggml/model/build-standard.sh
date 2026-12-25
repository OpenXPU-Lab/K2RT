#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CPU-only and authorized accelerator clients share the f68 C API.
# Neither variant links the private Stack model client.
set -euo pipefail
[[ ($# == 4 && $1 == cpu) || ($# == 5 && $1 == guarded) ]] || {
    echo 'usage: build-standard.sh cpu|guarded LLAMA_SOURCE LIB_DIR NEW_OUTPUT [ACCEPT_HEADER]' >&2
    exit 2
}
unset LD_PRELOAD LD_AUDIT
umask 077
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath -e "$2")
lib=$(realpath -e "$3")
extra=()
if [[ $1 == guarded ]]; then
    hook=$(realpath -e "$5")
    test -f "$hook"
    extra+=(-DK2RT_ACCEPT78 -include "$hook")
fi
mkdir -- "$4"
cd -- "$4"
mkdir h a b
while read -r digest name; do
    folder="$src/ggml/include"
    if [[ $name == llama.h ]]; then folder="$src/include"; fi
    sed 's/\r$//' "$folder/$name" >"h/$name"
    echo "$digest  h/$name" | sha256sum --strict -c -
done < <(cat "$here/ggml.sha256"; echo '3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2  ggml-opt.h'
    echo '961430f89e2553dbcd99e3e6c59826af9ec143f05911520c74f804d986ff3cd2  llama.h')
sha256sum "$lib/libllama.so.0" "$lib/libggml.so.0" "$lib/libggml-base.so.0" > libraries.sha256
if [[ $1 == cpu ]]; then sha256sum "$lib/libggml-cpu.so.0" >> libraries.sha256; fi
if [[ $1 == guarded ]]; then sha256sum "$hook" > hook.sha256; fi
for dest in a b; do
    "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -fno-fast-math -ffp-contract=off \
      -isystem h "${extra[@]}" "$here/standard.cpp" -Wl,-z,defs,-z,now "-Wl,-rpath-link,$lib" \
      -L"$lib" -l:libllama.so.0 -l:libggml.so.0 -l:libggml-base.so.0 -o "$dest/k2rt-ggml"
    if [[ $1 == cpu ]]; then
        "${CXX:-c++}" -std=c++17 -O2 -Werror -Wall -Wextra -isystem h "$here/eog75.cpp" \
          -Wl,-z,now,-z,defs "-Wl,-rpath-link,$lib" -L"$lib" \
          -l:libllama.so.0 -l:libggml.so.0 -l:libggml-base.so.0 -o "$dest/eog75"
    fi
done
cmp a/k2rt-ggml b/k2rt-ggml
if [[ $1 == cpu ]]; then cmp a/eog75 b/eog75; fi
sha256sum -c --strict libraries.sha256
sha256sum a/k2rt-ggml b/k2rt-ggml > SHA256SUMS
if [[ $1 == cpu ]]; then sha256sum a/eog75 b/eog75 >> SHA256SUMS; fi
cat SHA256SUMS
