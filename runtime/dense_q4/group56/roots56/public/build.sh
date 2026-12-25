#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# All modifications are in a disposable source tree.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
root=$(realpath -e "$1")
kl=$(realpath -e "$2")
dense=$(realpath -e "$3")
bridge=$(realpath -e "$4")
queue=$(realpath -e "$5")
duo=$(realpath -e "$6")
front=$(realpath -e "$7")
out=$(realpath -e "$8")
mode=$9
case $mode in
 a) core=$dense;;
 b|c) core=$(realpath -e "${10}");;
 d) core=$(realpath -e "${12}/native");;
 *) exit 2;;
esac
tmp=$(mktemp -d)
cd "$tmp"
echo "26c33c244c5ac633b97767c1f3bd08321f8e64fe3f6bf92bfe9912432635fc3f  $front
825b31a4116829c0636f62e9d6e3b2f0713730489f559b3139e3c315e185460d  $queue/integration.patch
470553390289168c205089dcc5ce22795072edfca8fb19e3cc4968499ae27388  $bridge/integration.patch
0de64c1a01716e52fd7aad35e34c413812c40d646e4dd60a0a91f86950440e8f  $dense/out/libk2rt.so"|sha256sum -c -
tar xf "$front"
g=llama/ggml/src/ggml-kunlun
sed -i 's/\r$//' "$g/ggml-kunlun.cpp" "$g/CMakeLists.txt" llama/src/llama-context.{cpp,h} llama/src/llama-model.cpp
git -C llama apply "$queue/integration.patch"
git -C llama apply "$bridge/integration.patch"
cp "$queue/single-rms-mul.inc" "$bridge"/k2rt-*.inc "$g/"
if [[ $mode = c || $mode = d ]];then
  cp "${11}/k2rt-scratch.inc" "$g/"
  git -C llama apply "${11}/scratch.patch"
fi
if [[ $mode = d ]];then
  cp "${12}/front/k2rt-model-weight.inc" "$g/"
  git -C llama apply "${12}/front/model.patch"
fi
mkdir -p kit/runtime/dense_q4 native
ln -s "$root/include" kit/include
src="$tmp/kit/runtime/dense_q4"
cp "$core"/{k2rt_dense_q4.h,dense_q4.cpp,exports.map} "$src/"
if [[ $mode = d ]];then cp "$core"/{model-weight.inc,k2rt_model_q4.h} "$src/";fi
cp "$dense/out/libk2rt.so" native/
python3 -IB "$d/overlay.py" "$g" "$src" "$duo"
mkdir -p "$out/ggml" "$out/dense"
cp "$g"/{ggml-kunlun.cpp,k2rt-*.inc} "$out/ggml/"
cp "$src"/* "$out/dense/"
sha256sum "$out"/{ggml,dense}/* > "$out/rendered.sha256"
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
"$CC" -std=c11 -Wall -Wextra -Werror -I"$root/include" -I"$src" "$d/../../graph/public/abi.c" -Lnative -lk2rt_dense_q4 -o abi
./abi
cmake -S llama -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$kl" -DGGML_KUNLUN=ON -DKUNLUN_USE_SYSTEM_LIBRARY=ON -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DOpenMP_gomp_LIBRARY=/usr/lib/x86_64-linux-gnu/libgomp.so.1 -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DK2RT_ROOT="$tmp/kit" -DK2RT_NATIVE_DIR="$tmp/native" -DCMAKE_SKIP_RPATH=ON
cmake --build build -j3 --target ggml-kunlun
file=build/bin/libggml-kunlun.so.0
readelf -d "$file" | grep -F '[libk2rt_dense_q4.so]'
LD_LIBRARY_PATH="$tmp/build/bin:$LD_LIBRARY_PATH" ldd -r "$file" | tee "$out/relocs"
if grep -E 'undefined symbol|not found' "$out/relocs"; then exit 4; fi
cp -L "$file" "$out/"
touch "$g/ggml-kunlun.cpp"
cmake --build build -j3 --target ggml-kunlun
cmp "$out/libggml-kunlun.so.0" "$file"
sha256sum "$out/libggml-kunlun.so.0" "$out/libk2rt_dense_q4.so"
