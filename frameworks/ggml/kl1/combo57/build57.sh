#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Offline host build. The caller supplies an initialized local toolchain.
set -euo pipefail
[[ $# == 7 ]] || { echo 'usage: build57.sh K2RT COMMON_TAR LLAMA_TAR FIXED_374 LEAD_FA_DIR RUST_LIB NEW_DIR' >&2; exit 2; }
: "${CC:=cc}" "${CXX:=c++}" "${XRE:?}" "${XDNN:?}" "${XTDK_DIR:?}"
export CC CXX LC_ALL=C PYTHONDONTWRITEBYTECODE=1
root=$(realpath -e -- "$1")
common_tar=$(realpath -e -- "$2")
front=$(realpath -e -- "$3")
fixed=$(realpath -e -- "$4")
fa=$(realpath -e -- "$5")
rust=$(realpath -e -- "$6")
out=$(realpath -m -- "$7")
case "$out/" in "$root/"*|"$fixed/"*|"$fa/"*) echo 'output must be a separate directory' >&2; exit 2;; esac

group="$root/runtime/dense_q4/group56"
host="$root/frameworks/ggml/kl1"
recipe="$root/tools/hpc/common/build-inputs"
pin() { printf '%s  %s\n' "$1" "$2" | sha256sum --strict -c -; }
: "${K2RT_VISIBLE57_SOURCE:?supply the locally held KV57 scan source for the optional device build}"
scan=$(realpath -e -- "$K2RT_VISIBLE57_SOURCE")
scan_hash=3c17bc642d8a7fd37dd499c0016e2f7f62f08e5af8d03245020286e492e0ca06
pin "$scan_hash" "$scan"
pin 05d182da60da11e8d6cbf352f716c81a4de8b1d107bc89eeda1c3ac044c79ed6 "$common_tar"
pin 26c33c244c5ac633b97767c1f3bd08321f8e64fe3f6bf92bfe9912432635fc3f "$front"
pin 0de64c1a01716e52fd7aad35e34c413812c40d646e4dd60a0a91f86950440e8f "$rust"
(
    cd "$recipe"
    sha256sum --strict --quiet -c SHA256SUMS
)
(
    cd "$group"
    for list in SHA256SUMS ROOTS56.SHA256SUMS SHA256SUMS.ffn57 SHA256SUMS.pp57 \
                SHA256SUMS.kv57 SHA256SUMS.whole57 SHA256SUMS.combo57; do
        sha256sum --strict --quiet -c "$list"
    done
)
mkdir -m 700 -- "$out"
work=$(mktemp -d)
printf 'work directory %s\n' "$work"
mkdir -m 700 "$work/common" "$work/base" "$out/artifacts"
mkdir -m 700 "$work/kv57"
cp "$group/kv57/public/"{build.sh,visible57.inc,patch.py} "$work/kv57/"
cp "$scan" "$work/kv57/kunlun-kv-max-visible57.xpu"
pin "$scan_hash" "$work/kv57/kunlun-kv-max-visible57.xpu"
tar --no-same-owner -xf "$common_tar" -C "$work"

# The existing Common builder installs twice for its image check. Retain one
# of those actual installs in a disposable copy, including its CMake metadata.
cp -r "$group"/{queue56,duo,capture} "$work/base/"
python3 -IB - "$work/base/capture/public/build-lib.sh" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
anchor = '    cp "$x/kit/include/kunlun/k200.h" "$out/$arm/"'
if s.count(anchor) != 1:
    raise ValueError('public Common install anchor differs')
p.write_text(s.replace(anchor, anchor + '\n    if [[ $arm == a ]]; then cp -a "$x/kit" "$out/prefix"; fi'))
PY
bash "$group/combo57/public/build.sh" "$group/ffn57/public" "$work/kv57" "$group/whole57/public" \
    "$work/base" "$work/lib" "$fixed" "$recipe" "$recipe" "$work/common"
kl="$work/common/prefix"
pin ce6c0fd003b37182a755651ec7e44dafb561cebb6e4682395e99f783f81dbfb2 "$kl/lib/libkunlunk200.so.0"
pin a6fd453f0b0f35b871a058a6af69be3487c92389262831c1a3dcd899a370683c "$kl/include/kunlun/k200.h"
pin c92645e03d0c0c6d024153b24edb3d99b094a56c3908ab8f028fa4cddccaddb8 "$work/common/cl-a/kunlun-kv-max-visible57.bin"
pin b78156d9033843780ef797c3e6e0e28fd3171dbe292b3be7c35528582627d610 "$work/common/cl-a/kunlun-kv-max-visible57.entry"
python3 -IB "$recipe/stage-m64.py" "$fixed" "$fa" "$work/fixed-fa"
cp "$work/fixed-fa/kunlun-pp-flash-attn.bin" "$kl/lib/kunlunk200/kernels/"
python3 -IB "$host/check_images.py" "$kl/lib/kunlunk200/kernels"

tree="$work/graph"
bash "$host/compose.sh" "$front" "$tree"
cd "$tree"
gg=llama/ggml/src/ggml-kunlun
src="$tree/kit/runtime/dense_q4"
python3 -IB "$group/ffn57/public/overlay.py" "$gg" "$src"
python3 -IB "$group/pp57/public/overlay.py" "$gg" "$src"
mkdir native
cp "$rust" native/libk2rt.so
export LD_LIBRARY_PATH="$tree/native:$kl/lib:$XDNN/so:$XRE/lib64"
args=(-std=c++17 -O2 -Wall -Wextra -Werror -pthread -I"$root/include" -I"$root/runtime/admission" -isystem "$XRE/include" -isystem "$kl/include")
for arm in a b; do
    "$CXX" "${args[@]}" -fPIC "-ffile-prefix-map=$tree=." -c "$src/dense_q4.cpp" -o native/dense_q4.o
    "$CXX" "${args[@]}" -fPIC "-ffile-prefix-map=$root=." -c "$root/runtime/native_arena/arena.cpp" -o native/arena.o
    "$CXX" -pthread -shared native/dense_q4.o native/arena.o \
        -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' -Lnative -Wl,--version-script,"$src/exports.map" \
        -lk2rt -L"$kl/lib" -lkunlunk200 -L"$XRE/lib64" -l:libxpurt.so.1 -o native/group.so
    cp native/group.so "native/$arm.so"
done
cmp native/a.so native/b.so
cp native/a.so native/libk2rt_dense_q4.so
"$CC" -std=c11 -Wall -Wextra -Werror -I"$root/include" -I"$src" "$group/graph/public/abi.c" -Lnative -lk2rt_dense_q4 -o abi
./abi
nm -D native/libk2rt_dense_q4.so | grep -F ' T k2rt_dense_ffn57_run@@K2RT_DENSE_FFN57_1.0'
nm -D native/libk2rt_dense_q4.so | grep -F ' T k2rt_dense_pp57_scope@@K2RT_DENSE_PP57_1.0'

# Keep the two established __FILE__ spellings. The directories themselves are
# historical compiler labels, not build dependencies or working locations.
paths="-fmacro-prefix-map=$tree/llama/src=/tmp/llama/src -fmacro-prefix-map=$tree/llama/ggml=/tmp/tmp.cTRh6FIuKP/llama/ggml"
cmake -S llama -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$kl" \
    -DGGML_KUNLUN=ON -DKUNLUN_USE_SYSTEM_LIBRARY=ON -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF \
    -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
    -DOpenMP_gomp_LIBRARY=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DK2RT_ROOT="$tree/kit" -DK2RT_NATIVE_DIR="$tree/native" \
    -DCMAKE_SKIP_RPATH=ON "-DCMAKE_CXX_FLAGS=$paths"
cmake --build build -j "${JOBS:-3}" --target llama ggml-kunlun
art="$out/artifacts"
readelf -d build/bin/libggml-kunlun.so.0 | grep -F '[libk2rt_dense_q4.so]'
for so in libllama.so.0 libggml-kunlun.so.0; do
    LD_LIBRARY_PATH="$tree/build/bin:$LD_LIBRARY_PATH" ldd -r "build/bin/$so" > "$art/$so.relocs"
    if grep -E 'undefined symbol|not found' "$art/$so.relocs"; then exit 4; fi
    cp -L "build/bin/$so" "$art/"
done
touch "$gg/ggml-kunlun.cpp" llama/src/llama-model.cpp
cmake --build build -j "${JOBS:-3}" --target llama ggml-kunlun
for so in libllama.so.0 libggml-kunlun.so.0; do cmp "$art/$so" "build/bin/$so"; done
cp native/libk2rt_dense_q4.so "$art/"
cp -L "$kl/lib/libkunlunk200.so.0" "$art/"
cd "$art"
sha256sum libkunlunk200.so.0 libggml-kunlun.so.0 libk2rt_dense_q4.so libllama.so.0 | tee SHA256SUMS
sha256sum --strict -c - <<'SHA'
ce6c0fd003b37182a755651ec7e44dafb561cebb6e4682395e99f783f81dbfb2  libkunlunk200.so.0
8dc32efad94f13d304a4e063e0b3a9f663421ead5dfea720a7e876319eed036c  libggml-kunlun.so.0
532fa8269821defdc2eb7c101179eeea5c5901a09d92c49149b885f2eae168b6  libk2rt_dense_q4.so
56a6bb63a2808d707ca0fd4cbe1765d10c89e60f5c809827bf9b03be2d93cf43  libllama.so.0
SHA
