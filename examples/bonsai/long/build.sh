#!/bin/bash
set -euo pipefail
out=$1
batch="${K2RT_BONSAI_BATCH_DIR:?set K2RT_BONSAI_BATCH_DIR}"
bin=$batch/build/bin
here=$(cd "$(dirname "$0")" && pwd)
test ! -e "$out"
mkdir "$out"
(cd "$bin"; sha256sum -c - <<'EOF'
a774efd2f01dd83a2fab66c3dfdb0b8ee9d22838912e4e9560204072a5ecd50b  libllama.so
6c384aa02bdd32f2849a7633950d7a70cea80fafa3991790516e3d32f387abfd  libggml.so
db3ec035f256bb4f38d3c2bb1b005cdb7403d45b3bed57c5ae1219fe4951d394  libggml-base.so
b0689821b8324ec1cc5c9c69e4626d1dfb6eb8755c715610c46b31ef3bd0c723  libggml-cpu.so
EOF
)
g++ -O3 -std=c++17 -march=native -Wall -Wextra -I"$batch/fork/include" -I"$batch/fork/ggml/include" \
    "$here/run.cpp" -L"$bin" -Wl,-rpath-link,"$bin" -lllama -lggml -lggml-base -lggml-cpu -o "$out/bonsai"
sha256sum "$out/bonsai" "$here"/{run.cpp,bridge.hpp} "$here/../../../runtime/kv_cache/paged.hpp" \
    "$batch/fork/include/llama.h" "$batch/fork/ggml/include"/{ggml,ggml-backend,ggml-cpu}.h > "$out/manifest"
env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH="$bin" ldd "$out/bonsai" > "$out/ldd"
cat "$out/ldd"
if grep -Ei 'not found|ggml-k200|libxpu' "$out/ldd"; then exit 1; fi
