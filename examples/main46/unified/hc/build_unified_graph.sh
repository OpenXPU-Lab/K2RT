#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ $# != 5 ]]; then
    echo 'usage: build_unified_graph.sh STAGED_LLAMA_SOURCE CONFIGURED_BUILD QSA_SOURCE FORMAL_HC_POST_SO NEW_OUTPUT' >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
src=$(realpath -- "$1")
build=$(realpath -- "$2")
qsa=$(realpath -- "$3")
hcpost=$(realpath -- "$4")
out=$5
export LC_ALL=C
grep -Fx "CMAKE_HOME_DIRECTORY:INTERNAL=$src" "$build/CMakeCache.txt" >/dev/null
echo "9cb31d07d42f07dc6028134aff39b5cc75bcad8b3fc54fcbfe9c6c518cb45126  $hcpost" | sha256sum -c -
mkdir -- "$out"
out=$(realpath -- "$out")
mkdir "$out/bin"
python3 -IB "$here/apply_unified_graph.py" "$src" "$qsa"
cmake --build "$build" --parallel "${BUILD_JOBS:-3}" --target llama ggml-cpu
cp -L -- "$build/bin/libllama.so.1" "$out/bin/"
install -m 0644 -- "$hcpost" "$out/bin/libggml-cpu.so.1"
cd "$out/bin"
strings libllama.so.1 > "$out/symbols.txt"
for symbol in k2rt46_hc_shared_host_v1 k2rt46_gdn_v1 k2rt46_qsa_direct_v1 k2rt46_top8_rows_v1; do
    grep -Fx "$symbol" "$out/symbols.txt" >/dev/null
done
LD_LIBRARY_PATH="$PWD:$build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd -r libllama.so.1 > "$out/ldd.txt" 2>&1
if grep -Eq 'undefined symbol|not found' "$out/ldd.txt"; then
    cat "$out/ldd.txt" >&2
    exit 1
fi
sha256sum libllama.so.1 libggml-cpu.so.1 > "$out/elf.sha256"
