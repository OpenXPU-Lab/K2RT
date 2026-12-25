#!/bin/bash
# K2RT root, paths to upstream ggml sources, verified K2RT tensor library
# directory and an empty output folder. This step never opens a device.
set -euo pipefail
ggml=$(realpath "$1")
runtime=$(realpath "$2")
out=$(realpath -m "$3")
mkdir -p "$out/bin"
cmake -S frameworks/ggml -B "$out/build" -DGGML_SRC="$ggml" -DK2RT_LIBDIR="$runtime" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_SKIP_RPATH=ON
cmake --build "$out/build" -j3 --target ggml-k2rt ggml-k2rt-check
cp "$out/build/"{libggml-k2rt.so,ggml-k2rt-check} "$out/bin/"
cp -L "$out/build/upstream/src/"{libggml.so.0,libggml-base.so.0} "$out/bin/"
export LD_LIBRARY_PATH="$out/bin:$runtime"
for file in libggml-k2rt.so ggml-k2rt-check; do
  ldd -r "$out/bin/$file" | tee "$out/$file.ldd"
  if grep -Eq 'not found|undefined symbol' "$out/$file.ldd"; then exit 1; fi
done
sha256sum "$out/bin/"* "$runtime/"{libk2rt.so,libk2rt_tensor.so,k2rt-tensor-worker} \
  frameworks/ggml/*.{cpp,sh} frameworks/ggml/CMakeLists.txt "$ggml"/include/{ggml,ggml-backend,gguf}.h \
  "$ggml"/src/ggml-backend-impl.h > "$out/hashes.sha256"
cp "$ggml/../LICENSE" "$out/bin/LICENSE"
(cd "$out/bin" && sha256sum LICENSE ggml-k2rt-check libggml.so.0 libggml-base.so.0 libggml-k2rt.so > SHA256SUMS)
