#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Continue the public, local wide/overlap + GDN stage. This script never starts a service.
set -euo pipefail
if [[ $# != 8 ]]; then
    echo 'usage: build_unified.sh K2RT_ROOT STAGE NATIVE17_SO MODEL_GGUF HC_LOADERS SHARED_LOADERS QSA_SOURCE QSA_LOADERS' >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -- "$1")
out=$(realpath -- "$2")
runtime=$(realpath -- "$3")
model=$(realpath -- "$4")
hc=$(realpath -- "$5")
shared=$(realpath -- "$6")
qsa_source=$(realpath -- "$7")
qsa_loaders=$(realpath -- "$8")
compiler=${CXX:-g++}
export LC_ALL=C
for f in src/resident.cpp src/gdn_owner.inc src/gdn46_native.cpp src/plan.inc; do
    test -f "$out/$f"
done
for f in src assets provider; do test -d "$out/$f"; done
for f in libk2rt41.so .libk2rt41.so.pending hc40-stage.json qsa-stage.json unified.sha256 unified-build; do
    test ! -e "$out/$f" && test ! -L "$out/$f"
done
test -f "$qsa_source/stage_unified_qsa.py"
test -f "$model"
(cd "$root"; sha256sum -c "$here/public-base.sha256")
echo '05b6cf58daaaa21a59047f7766771fa022d2539cfc03f0c3ab2cb5acb068098f  SHA256SUMS' | (
    cd "$qsa_source"; sha256sum -c - && sha256sum -c SHA256SUMS
)
echo "edc16912366dc53564c9985c5790c8a74406953ba0404718d1c6f630f2c1a3fa  $runtime" | sha256sum -c -
build="$out/unified-build"
mkdir "$build"
lib="$root/native/kl1"
dense="$root/examples/main45/operators/dense"
ops="$root/examples/main46/operators"
packers=("$lib/native_weight.cpp" "$dense"/{w8k32,out46,w13ew}/pack.cpp "$dense/w13/affine.cpp"
         "$ops"/{iq4,w5}/pack.cpp)
"$compiler" -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -shared \
    "$dense/w8k32/pack.cpp" -o "$build/hc40-pack.so"
mkdir -p "$out/assets/hc40"
test ! -L "$out/assets/hc40"
test ! -e "$out/assets/hc40/weights"
test ! -L "$out/assets/hc40/weights"
python3 -IB "$here/pack_weights.py" "$model" "$build/hc40-pack.so" "$out/assets/hc40/.packed" \
    "$here/source.json" "$here/expected.json"
mv -T -- "$out/assets/hc40/.packed" "$out/assets/hc40/weights"
python3 -IB "$here/stage_hc.py" "$out" "$hc" "$shared"
python3 -IB "$qsa_source/stage_unified_qsa.py" "$out/src" "$out/assets" "$qsa_loaders" "$runtime" "$out/qsa-stage.json"
mkdir -p "$out/runtime"
canonical="$out/runtime/libk2rt-v04-native.so"
if [[ -e "$canonical" ]]; then
    cmp -- "$runtime" "$canonical"
else
    install -m 0644 -- "$runtime" "$canonical"
fi
cd "$out/src"
sources=(resident.cpp gdn46_native.cpp dispatch.cpp moe45.cpp pack.cpp adapter.cpp iq2s.cpp halfbound.cpp
         iq3xxs.cpp id18r.cpp wsd43.cpp hc.cpp shared.cpp "${packers[@]}")
flags=(-I. -I"$root/examples" -I"$lib" -I"$root/include"
       -I"$out/provider/backends/kl1/v04" -I"$out/provider/include"
       -DK2RT_MOE44_GU=1 -DK2RT52_OVERLAP=1 -DK2RT52_TRACE=1
       -O3 -march=haswell -std=c++17 -pthread -Wall -Wextra -Werror -fno-fast-math
       -ffp-contract=off -fPIC -shared)
for arm in a b; do
    "$compiler" "${flags[@]}" "${sources[@]}" -L"$out/runtime" -lk2rt-v04-native -ldl \
        -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN/runtime' -o "$build/lib-$arm.so"
done
cmp "$build/lib-a.so" "$build/lib-b.so"
pending="$out/.libk2rt41.so.pending"
install -m 0644 -- "$build/lib-a.so" "$pending"
nm -D --defined-only "$pending" > "$build/exports.txt"
for symbol in k2rt41_open_v1 k2rt41_close_v1 k2rt46_gdn_v1 k2rt46_hc_shared_host_v1 k2rt46_qsa_direct_v1 k2rt46_top8_rows_v1; do
    grep -qE " T $symbol$" "$build/exports.txt"
done
readelf -V "$pending" > "$build/abi.txt"
grep -Fq K2RT_Q414_1.0 "$build/abi.txt"
LD_LIBRARY_PATH="$out/runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd -r "$pending" > "$build/ldd.txt" 2>&1
if grep -Eq 'undefined symbol|not found' "$build/ldd.txt"; then
    cat "$build/ldd.txt" >&2
    exit 1
fi
mv -T -- "$pending" "$out/libk2rt41.so"
cd "$out"
sha256sum libk2rt41.so runtime/libk2rt-v04-native.so hc40-stage.json qsa-stage.json \
    assets/hc40/weights/manifest.json > unified.sha256
cat unified.sha256
