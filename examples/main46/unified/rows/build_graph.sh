#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 || ($# == 5 && $5 == --prepared) ]] || {
    echo 'usage: build_graph.sh UNIFIED_GRAPH_SOURCE CONFIGURED_BUILD HC_POST_SO NEW_OUTPUT [--prepared]' >&2; exit 2;
}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
src=$(realpath -- "$1")
build=$(realpath -- "$2")
formal=$(realpath -- "$3")
grep -Fx "CMAKE_HOME_DIRECTORY:INTERNAL=$src" "$build/CMakeCache.txt" >/dev/null
echo "9cb31d07d42f07dc6028134aff39b5cc75bcad8b3fc54fcbfe9c6c518cb45126  $formal" | sha256sum -c -
mkdir -- "$4"
out=$(realpath -- "$4")
mkdir "$out/bin"
if [[ ${5-} == --prepared ]]; then
    grep -Fq 'k2rt46_hc_shared_rows_v1' "$src/src/moe-main41.h"
    grep -Fq 'K2RT46_HC_ROWS' "$src/src/hc-shared46.h"
else
    python3 -IB "$here/apply_rows.py" graph "$src/src"
fi
cmake --build "$build" --parallel "${BUILD_JOBS:-3}" --target llama ggml-cpu
cp -L "$build/bin/libllama.so.1" "$out/bin/"
install -m 0644 "$formal" "$out/bin/libggml-cpu.so.1"
cd "$out/bin"
strings libllama.so.1 > "$out/symbols.txt"
for symbol in k2rt46_hc_shared_rows_v1 k2rt46_hc_shared_host_v1 k2rt46_gdn_v1 k2rt46_qsa_direct_v1; do
    grep -Fx "$symbol" "$out/symbols.txt" >/dev/null
done
LD_LIBRARY_PATH="$PWD:$build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd -r ./libllama.so.1 > "$out/ldd.txt" 2>&1
! grep -Eq 'undefined symbol|not found' "$out/ldd.txt"
sha256sum libllama.so.1 libggml-cpu.so.1 > "$out/elf.sha256"
