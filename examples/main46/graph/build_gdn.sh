#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 2 ]] || { echo 'usage: build_graph.sh LLAMA_CPP_CHECKOUT NEW_BUILD_ROOT' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
base="$here/../../main42/graph"
prev="$here/../../main45/graph"
checkout=$(realpath "$1")
revision=0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4
test "$(git -C "$checkout" rev-parse HEAD)" = "$revision"
mkdir -- "$2"
output=$(realpath "$2")
mkdir "$output/source"
git -C "$checkout" archive --format=tar "$revision" | tar -xf - -C "$output/source"
python3 -IB "$base/check.py" --source "$checkout" --stage "$output/source" \
    --sse-patcher "$base/apply_server_patch.py" | tee "$output/source-verified.json"
(
    cd "$output/source"
    sha256sum -c "$prev/before.sha256"
    python3 -IB "$prev/apply.py" "$PWD"
    sha256sum -c "$prev/after.sha256"
    python3 -IB "$here/apply46.py" "$PWD"
    sha256sum -c "$here/after.sha256"
    python3 -IB "$here/gdn_apply.py" "$PWD"
    if [[ ${K2RT46_BUILD_CAPTURE:-0} == 1 ]]; then
        python3 -IB "$here/capture_apply.py" "$PWD"
    fi
    ops=ggml/src/ggml-cpu/ops.cpp
    git -C "$checkout" show "${revision}:$ops" | cmp - "$ops"
    patch -p1 --fuzz=0 < "$prev/../hc-post.patch"
    sha256sum -c "$prev/hc-after.sha256"
)
export CC=gcc-11 CXX=g++-11 LC_ALL=C
cmake -S "$output/source" -B "$output/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_COMMIT="$revision" -DLLAMA_BUILD_NUMBER=13326 \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF -DGGML_CCACHE=OFF \
    -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_F16C=ON -DGGML_FMA=ON -DGGML_BMI2=ON \
    -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DGGML_OPENMP_FETCH=OFF
cmake --build "$output/build" --parallel "${BUILD_JOBS:-2}" --target llama-server llama-completion
cd "$output/build/bin"
strings libllama.so.1 | grep -Fx k2rt46_top8_rows_v1 >/dev/null
strings libllama.so.1 | grep -Fx k2rt46_gdn_v1 >/dev/null
nm -C libggml-cpu.so.1 | grep -F dsv4_hc_post >/dev/null
sha256sum llama-server llama-completion libllama.so.1 libllama-server-impl.so libggml{,-base,-cpu}.so.1 > "$output/engine-sha256.txt"
ldd -r libllama.so.1 libggml-cpu.so.1 > "$output/ldd.txt" 2>&1
! grep -E 'undefined symbol|not found' "$output/ldd.txt"
