#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the pinned upstream smoke runner or its same-owner K2RT adapter.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$1")
out=$(realpath -m "$2")
mode=$3
[[ $mode == upstream || $mode == route ]] || exit 2
: "${XRE:?external XRE 4.33 root}" "${XDNN:?external XDNN 20220919 root}" "${XTDK_DIR:?XTDK root}"
jobs=${JOBS:-4}
umask 022
mkdir "$out"
prefix="$out/prefix"
lib=6c71021078922324176dfb38540399474d442a65
llama=cbd37dcec33bcaf7c16b3ad35c51fa83baa903a2
test "$(git -C "$src/llama" rev-parse "$llama:vendor/KunlunK200")" = "$lib"
mkdir -p "$out/source/lib" "$out/source/llama"
git -C "$src/lib" archive "$lib" | tar xf - -C "$out/source/lib"
git -C "$src/llama" archive "$llama" | tar xf - -C "$out/source/llama"
src="$out/source"
if [[ $mode == route ]]; then
    python3 -IB "$here/kvguard/stage.py" --source "$src" --out "$out/routed" > "$out/adapter.sha256"
    printf '932d6d32425bf4d673289eb218dd264e31c728f2ee7b887aac8bcc1bd75b7b63  %s\n' "$out/routed/stage.json" | sha256sum -c -
    src="$out/routed"
fi
printf 'e97dc7d2ce0f34df8d6584d1e9eb49e22344ce55c2cd2dcc9ff0e9ca88bff0f5  %s\n' "$XDNN/so/libxpuapi.so" | sha256sum -c -
printf '9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  %s\n' "$XRE/lib64/libxpurt.so" | sha256sum -c -
export LD_LIBRARY_PATH="$XRE/lib64:$XDNN/so:$XTDK_DIR/shlib:$XTDK_DIR/lib"
cmake -S "$src/lib" -B "$out/math" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DKUNLUN_BUILD_BENCHMARKS=OFF
cmake --build "$out/math" --parallel "$jobs"
cmake --install "$out/math"
python3 -IB "$here/check_images.py" "$out/math/lib/kunlunk200/kernels" "$prefix/lib/kunlunk200/kernels" > "$out/images.json"
cmake -S "$src/llama" -B "$out/llama" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_PREFIX_PATH="$prefix" \
    -DGGML_KUNLUN=ON -DKUNLUN_USE_SYSTEM_LIBRARY=ON -DGGML_BACKEND_DL=OFF \
    -DGGML_NATIVE=OFF -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF \
    -DGGML_BMI2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_LLAMAFILE=OFF \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$out/llama" --parallel "$jobs" --target kunlun-llm-smoke
install -D -m 755 "$out/llama/bin/kunlun-llm-smoke" "$prefix/bin/kunlun-llm-smoke"
cp -a "$out/llama/bin/"*.so* "$prefix/lib/"
install -D -m 644 "$src/llama/LICENSE" "$prefix/share/llama.cpp/LICENSE"
(cd "$prefix"; find bin lib share -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
