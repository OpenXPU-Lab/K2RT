#!/usr/bin/env bash
# build_hal.sh IREE_SOURCE_TARBALL_DIR IMAGES_DIR OUT [--template PATH]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
frozen=$(realpath "$1")
images=$(realpath "$2")
mkdir -p "$3"
out=$(realpath "$3")
shift 3
(cd "$frozen" && echo "50bf14dea99f6e0647a4f169580e125dfd053a420f45950d1681576b5c5716b4  iree-v3.12.0.tar.gz
f77f842e996f5bbfa25305a7b38b40d1325fb44154f2bf9880c58356ece92c62  flatcc-9362cd0.tar.gz" | sha256sum -c -)
iree-compile --version
python3 "$here/pack.py" "$images" "$out" "$@"
profile=fixed
if [[ ${K2RT_ROWS16:-0} == 1 ]]; then profile=rows16; fi
python3 "$here/../admission/inspect_kl1.py" "$profile" "$images" \
    --graph "$out/quant.vmfb" > "$out/admission-graph.json"
root=$(mktemp -d)
trap 'rm -rf -- "$root"' EXIT
tar -xzf "$frozen/iree-v3.12.0.tar.gz" -C "$root"
iree="$root/iree-3.12.0"
tar -xzf "$frozen/flatcc-9362cd0.tar.gz" -C "$iree/third_party/flatcc" --strip-components=1
cmake -G Ninja -S "$here" -B "$root/build" -DCMAKE_BUILD_TYPE=Release \
  -DIREE_ROOT="$iree" -DKL1_OUTPUT="$out" -DIREE_ENABLE_LIBBACKTRACE=OFF \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DIREE_BUILD_COMPILER=OFF -DIREE_BUILD_TESTS=OFF -DIREE_BUILD_SAMPLES=OFF \
  -DIREE_BUILD_BENCHMARKS=OFF -DIREE_BUILD_PYTHON_BINDINGS=OFF \
  -DIREE_HAL_DRIVER_DEFAULTS=OFF -DIREE_HAL_EXECUTABLE_LOADER_DEFAULTS=OFF
cd "$root/build"
ninja -j 8 anchor
python3 - "$out" <<'PY'
import pathlib, shlex, subprocess, sys
out = pathlib.Path(sys.argv[1])
link = subprocess.check_output(["ninja","-t","commands","anchor"],text=True).splitlines()[-1]
(out/"anchor.txt").write_text(link+"\n")
libs = list(dict.fromkeys(x for x in shlex.split(link) if x.endswith(".a")))
if "libkl1_adapter.a" not in libs or not any("vm" in x for x in libs):
    raise SystemExit("missing KL1 or IREE archive")
subprocess.run(["ar","-M"],input="CREATE libkl1hal.a\n"
               +"".join("ADDLIB "+x+"\n" for x in libs)+"SAVE\nEND\n",text=True,check=True)
PY
cp libkl1hal.a "$out/"
sha256sum "$out"/{libkl1hal.a,qimages.h,quant.vmfb}
