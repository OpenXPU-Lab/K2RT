#!/bin/bash
# Linux, offline. Keep IREE and generated headers in the disposable build tree.
set -euo pipefail
frozen=$(realpath "$1")
work=$2
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$work"
cd "$work"
(cd "$frozen" && echo "50bf14dea99f6e0647a4f169580e125dfd053a420f45950d1681576b5c5716b4  iree-v3.12.0.tar.gz
f77f842e996f5bbfa25305a7b38b40d1325fb44154f2bf9880c58356ece92c62  flatcc-9362cd0.tar.gz" | sha256sum -c -)
tar -xzf "$frozen/iree-v3.12.0.tar.gz"
iree="$PWD/iree-3.12.0"
tar -xzf "$frozen/flatcc-9362cd0.tar.gz" -C "$iree/third_party/flatcc" --strip-components=1
cmake -G Ninja -S "$here" -B build -DCMAKE_BUILD_TYPE=Release \
  -DIREE_ROOT="$iree" -DOUTPUT="$PWD" -DIREE_ENABLE_LIBBACKTRACE=OFF \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DIREE_BUILD_COMPILER=OFF -DIREE_BUILD_TESTS=OFF -DIREE_BUILD_SAMPLES=OFF \
  -DIREE_BUILD_BENCHMARKS=OFF -DIREE_BUILD_PYTHON_BINDINGS=OFF \
  -DIREE_HAL_DRIVER_DEFAULTS=OFF -DIREE_HAL_EXECUTABLE_LOADER_DEFAULTS=OFF
cd build
ninja -j 8 anchor
python3 - <<'PY'
import shlex, subprocess
link=subprocess.check_output(["ninja","-t","commands","anchor"],text=True).splitlines()[-1]
libs=list(dict.fromkeys(x for x in shlex.split(link) if x.endswith(".a")))
if not any("vm" in x for x in libs):
    raise RuntimeError("missing IREE runtime")
subprocess.run(["ar","-M"], input="CREATE libiree.a\n"+"".join("ADDLIB "+x+"\n" for x in libs)+"SAVE\nEND\n",text=True,check=True)
PY
