#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 8 ]] || { echo 'usage: build_gdn.sh K2RT_ROOT NATIVE17_SO M4_LOADERS BASE_ASSETS GDN_IMAGES PACKED WIDE_LOADERS NEW_OUT' >&2; exit 2; }
root=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
so=$(realpath "$2")
images=$(realpath "$3")
base=$(realpath "$4")
gdn=$(realpath "$5")
weights=$(realpath "$6")
wide=$(realpath "$7")
out=$8
mkdir -- "$out"
out=$(realpath "$out")
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$out/provider"
python3 -IB "$here/wide/resident/stage.py" "$root" "$here/wide/dispatch" "$out/wide"
python3 -IB "$here/overlap/stage.py" "$out/wide" "$out/rows"
python3 -IB "$here/loaders.py" "$images" "$out/assets"
python3 -IB - "$here/wide/images.json" "$wide" "$out/assets" <<'PY'
import hashlib,json,sys
from pathlib import Path
index,wide,out=map(Path,sys.argv[1:])
items=json.loads(index.read_bytes())
if set(items)!={"gather","scatter","append","mac8","fold8","mac16","fold16"}:
    raise ValueError("wide image set")
for name,info in items.items():
    dst=out/(name+".bin")
    payload=(wide/dst.name).read_bytes()
    size=info["raw_bytes"]
    if (len(payload)!=info["loader_bytes"] or any(payload[size:]) or
        hashlib.sha256(payload).hexdigest()!=info["loader_sha256"] or
        hashlib.sha256(payload[:size]).hexdigest()!=info["raw_sha256"]):
        raise ValueError(name)
    if name in {"gather","scatter"}:
        if dst.read_bytes()!=payload: raise ValueError("incompatible gather / scatter")
    else:
        with dst.open("xb") as fp: fp.write(payload)
PY
mkdir "$out/src"
sh "$root/examples/main43/native/stage_sources.sh" "$out/src"
cp "$root"/examples/main45/native/* "$out/src/"
cp "$out"/rows/* "$out/src/"
python3 -IB "$here/integrate.py" "$out/src"
python3 -IB "$here/gdn_stage.py" "$out" "$gdn" "$weights"
for n in encode.bin decode12.bin sdnn.bin fold.bin combine.bin group13.bin fold43e.bin          rom12.bin u_gu.bin u_down.bin params.bin quant.loader.bin onchip.loader.bin; do
    test -f "$base/$n"
    install -m 0644 "$base/$n" "$out/assets/$n"
done
if [[ ${K2RT46_STAGE_ONLY:-0} == 1 ]]; then exit 0; fi
cd "$out/src"
lib="$root/native/kl1"
dense="$root/examples/main45/operators/dense"
ops="$root/examples/main46/operators"
packers=("$lib/native_weight.cpp" "$dense"/{w8k32,out46,w13ew}/pack.cpp "$dense/w13/affine.cpp"
         "$ops"/{iq4,w5}/pack.cpp)
"${CXX:-g++}" -I"$root/examples" -I"$lib" -DK2RT_MOE44_GU=1 -DK2RT52_OVERLAP=1 -DK2RT52_TRACE=0 -O3 -march=haswell -std=c++17 -pthread -Wall -Wextra -Werror     -fno-fast-math -ffp-contract=off -fPIC -shared -I"$out/provider/backends/kl1/v04"     -I"$out/provider/include" -I"$root/include"     resident.cpp gdn46_native.cpp dispatch.cpp moe45.cpp pack.cpp adapter.cpp iq2s.cpp halfbound.cpp iq3xxs.cpp id18r.cpp wsd43.cpp "${packers[@]}"     -L"$(dirname "$so")" -l:"$(basename "$so")" -ldl -Wl,-z,defs,-z,now '-Wl,-rpath,$ORIGIN' -o "$out/libk2rt46-joint.so"
readelf -V "$out/libk2rt46-joint.so" | grep -F K2RT_Q414_1.0 >/dev/null
nm -D --defined-only "$out/libk2rt46-joint.so" | grep -E ' T k2rt46_gdn_v1$'
sha256sum "$out/libk2rt46-joint.so"
