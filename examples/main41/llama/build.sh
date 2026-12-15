#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export LC_ALL=C

if (( $# < 2 || $# > 3 )) || [[ ${3:-} != "" && ${3:-} != --sse ]]; then
    printf 'Usage: bash build.sh LLAMA_CPP_CHECKOUT NEW_BUILD_ROOT [--sse]\n' >&2
    exit 2
fi
package=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
checkout=$(cd "$1" && pwd)
revision=0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4
test "$(git -C "$checkout" rev-parse HEAD)" = "$revision"
sse=()
if [[ ${3:-} == --sse ]]; then
    patcher="$package/../strata/apply_server_patch.py"
    if [[ ! -f $patcher ]]; then
        patcher="$package/../strata/export/apply_server_patch.py"
    fi
    test -f "$patcher"
    sse=(--sse-patcher "$patcher")
fi

mkdir -- "$2"
build_root=$(cd "$2" && pwd)
mkdir "$build_root/source"
git -C "$checkout" archive --format=tar "$revision" | tar -xf - -C "$build_root/source"
python3 -IB "$package/check.py" --source "$checkout" --stage "$build_root/source" "${sse[@]}" \
    | tee "$build_root/source-verified.json"

cmake -S "$build_root/source" -B "$build_root/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_COMMIT="$revision" -DLLAMA_BUILD_NUMBER=13326 \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF -DGGML_CCACHE=OFF \
    -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_F16C=ON -DGGML_FMA=ON -DGGML_BMI2=ON \
    -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DGGML_OPENMP_FETCH=OFF
cmake --build "$build_root/build" --parallel "${BUILD_JOBS:-2}" --target llama-server llama-completion

cd "$build_root/build/bin"
./llama-server --version
sha256sum llama-server llama-completion libllama.so.1 libllama-server-impl.so libggml{,-base,-cpu}.so.1 \
    > "$build_root/engine-sha256.txt"
