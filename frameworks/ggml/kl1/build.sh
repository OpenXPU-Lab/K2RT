#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Host build only. Requires the locally licensed toolchain and the DUO56 prefix.
set -euo pipefail
[[ $# == 4 || ( $# == 5 && ${5:-} == --managed ) ]] || { echo 'usage: build.sh LLAMA_GIT_OR_TAR KL_PREFIX RUST_LIB NEW_DIRECTORY [--managed]' >&2; exit 2; }
: "${CC:=cc}" "${CXX:=c++}" "${XRE:?}" "${XDNN:?}"
export CC CXX
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
group="$root/runtime/dense_q4/group56"
kl=$(realpath -e "$2")
rust=$(realpath -e "$3")
tmp=$(realpath -m "$4")
grep -Fq common_q4_duo56_count "$kl/include/kunlun/k200.h"
python3 -IB "$here/check_images.py" "$kl/lib/kunlunk200/kernels"
bash "$here/compose.sh" "$1" "$tmp" "${@:5}"
cd "$tmp"
src="$tmp/kit/runtime/dense_q4"
g=llama/ggml/src/ggml-kunlun
out="$tmp/artifacts"
mkdir native "$out"
if [[ ${5:-} == --managed ]]; then
    printf '\ntarget_compile_features(ggml-kunlun PRIVATE cxx_std_17)\n' >> "$g/CMakeLists.txt"
fi
cp "$rust" native/libk2rt.so
export LD_LIBRARY_PATH="$tmp/native:$kl/lib:$XDNN/so:$XRE/lib64"
args=(-std=c++17 -O2 -Wall -Wextra -Werror -pthread -I"$root/include" -I"$root/runtime/admission" -isystem "$XRE/include" -isystem "$kl/include")
for arm in a b; do
    "$CXX" "${args[@]}" -fPIC "-ffile-prefix-map=$tmp=." -c "$src/dense_q4.cpp" -o native/dense_q4.o
    "$CXX" "${args[@]}" -fPIC "-ffile-prefix-map=$root=." -c "$root/runtime/native_arena/arena.cpp" -o native/arena.o
    "$CXX" -pthread -shared native/dense_q4.o native/arena.o \
      -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' -Lnative -Wl,--version-script,"$src/exports.map" \
      -lk2rt -L"$kl/lib" -lkunlunk200 -L"$XRE/lib64" -l:libxpurt.so.1 -o native/group.so
    cp native/group.so "native/$arm.so"
done
cmp native/a.so native/b.so
cp native/a.so native/libk2rt_dense_q4.so
cp native/libk2rt_dense_q4.so "$out/"
"$CC" -std=c11 -Wall -Wextra -Werror -I"$root/include" -I"$src" "$group/graph/public/abi.c" -Lnative -lk2rt_dense_q4 -o abi
./abi
# The device comparison used two builds. Map only __FILE__ in diagnostics
# to those source roots, independent of the caller's working directory.
paths="-fmacro-prefix-map=$tmp/llama/src=/tmp/llama/src -fmacro-prefix-map=$tmp/llama/ggml=/tmp/tmp.5ASIgCzN8E/llama/ggml"
cmake -S llama -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$kl" -DGGML_KUNLUN=ON -DKUNLUN_USE_SYSTEM_LIBRARY=ON -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DOpenMP_gomp_LIBRARY=/usr/lib/x86_64-linux-gnu/libgomp.so.1 -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DK2RT_ROOT="$tmp/kit" -DK2RT_NATIVE_DIR="$tmp/native" -DCMAKE_SKIP_RPATH=ON "-DCMAKE_CXX_FLAGS=$paths"
cmake --build build -j "${JOBS:-3}" --target llama ggml-kunlun
readelf -d build/bin/libggml-kunlun.so.0 | grep -F '[libk2rt_dense_q4.so]'
for so in libllama.so.0 libggml-kunlun.so.0; do
    LD_LIBRARY_PATH="$tmp/build/bin:$LD_LIBRARY_PATH" ldd -r "build/bin/$so" > "$out/$so.relocs"
    if grep -E 'undefined symbol|not found' "$out/$so.relocs"; then exit 4; fi
    cp -L "build/bin/$so" "$out/"
done
touch "$g/ggml-kunlun.cpp" llama/src/llama-model.cpp
cmake --build build -j "${JOBS:-3}" --target llama ggml-kunlun
for so in libllama.so.0 libggml-kunlun.so.0; do cmp "$out/$so" "build/bin/$so"; done
cd "$out"
sha256sum libggml-kunlun.so.0 libk2rt_dense_q4.so libllama.so.0 | tee SHA256SUMS
