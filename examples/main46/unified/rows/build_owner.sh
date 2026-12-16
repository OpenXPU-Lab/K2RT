#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo 'usage: build_owner.sh PUBLIC_K2RT CLEAN_UNIFIED_STAGE NEW_OUTPUT' >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -- "$1")
stage=$(realpath -- "$2")
mkdir -- "$3"
out=$(realpath -- "$3")
mkdir "$out/src" "$out/runtime"
cp -R -- "$stage/src/." "$out/src/"
install -m 0644 "$stage/runtime/libk2rt-v04-native.so" "$out/runtime/"
echo 'edc16912366dc53564c9985c5790c8a74406953ba0404718d1c6f630f2c1a3fa  libk2rt-v04-native.so' | (
    cd "$out/runtime"; sha256sum -c -
)
python3 -IB "$here/apply_rows.py" owner "$out/src"
lib="$root/native/kl1"
dense="$root/examples/main45/operators/dense"
ops="$root/examples/main46/operators"
cd "$out/src"
sources=(resident.cpp gdn46_native.cpp dispatch.cpp moe45.cpp pack.cpp adapter.cpp iq2s.cpp halfbound.cpp
         iq3xxs.cpp id18r.cpp wsd43.cpp hc.cpp shared.cpp "$lib/native_weight.cpp"
         "$dense"/{w8k32,w13ew,out46}/pack.cpp "$dense/w13/affine.cpp" "$ops"/{iq4,w5}/pack.cpp)
for side in a b; do
    "${CXX:-g++}" -I. -I"$root/examples" -I"$lib" -I"$root/include" -I"$stage/provider/include" \
        -I"$stage/provider/backends/kl1/v04" -DK2RT_MOE44_GU=1 -DK2RT52_OVERLAP=1 -DK2RT52_TRACE=1 \
        -O3 -march=haswell -std=c++17 -pthread -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
        -fPIC -shared "${sources[@]}" -L"$out/runtime" -lk2rt-v04-native -ldl \
        -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN/runtime' -o "$out/lib-$side.so"
done
cmp "$out/lib-a.so" "$out/lib-b.so"
nm -D --defined-only "$out/lib-a.so" > "$out/exports.txt"
for name in k2rt46_hc_shared_rows_v1 k2rt46_hc_shared_host_v1 k2rt46_gdn_v1 k2rt46_qsa_direct_v1; do
    grep -qE " T $name$" "$out/exports.txt"
done
LD_LIBRARY_PATH="$out/runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd -r "$out/lib-a.so" > "$out/ldd.txt" 2>&1
! grep -Eq 'undefined symbol|not found' "$out/ldd.txt"
install -m 0644 "$out/lib-a.so" "$out/libk2rt41.so"
cd "$out"
sha256sum libk2rt41.so runtime/libk2rt-v04-native.so > SHA256SUMS
cat SHA256SUMS
