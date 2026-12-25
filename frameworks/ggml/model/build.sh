#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Compile existing, separately supplied dependencies. No device or model use.
set -euo pipefail
# Optional build receipt from runtime/dense_q4/build.sh --stack. This
# authenticates build inputs against a caller pin, never device eligibility.
receipt=
if [[ ${1:-} == --runtime-pins ]]; then
    (( $# >= 9 )) || exit 2
    receipt=$(realpath -e "$2")
    receipt_sha=$3
    [[ $receipt_sha =~ ^[0-9a-f]{64}$ ]] || exit 2
    shift 3
fi
corpus=0
if [[ ${1:-} == --corpus ]]; then
    [[ -n $receipt && $# == 8 && $2 == short ]] || exit 2
    corpus=1
    shift
fi
[[ $# == 6 || $# == 7 ]] || { echo 'build.sh short|long COMMON_PREFIX GGML_INCLUDE GGML_LIBS RUNTIME_DIR NEW_DIR [ACCEPT_HEADER]' >&2; exit 2; }
umask 077
unset LD_PRELOAD LD_AUDIT
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
common=$(realpath -e "$2")
inc=$(realpath -e "$3")
gg=$(realpath -e "$4")
rt=$(realpath -e "$5")
case "$1" in
  short) edition=(-DK2RT_WIDE_SHORT -DK2RT_LONG59_V2=0)
         dense=45be3c9e3fae651890fdaa6f0d03d18238c0c14212f7a99f4e94d46a7cb392c3 ;;
  long)  edition=(-DK2RT_WIDE_LONG -DK2RT_LONG59_V2=1)
         dense=5f401a05671943c07d4e835cf23c3d789dea9628ac71ff45ca67467e295219e9 ;;
  *) exit 2 ;;
esac
if (( corpus )); then edition+=(-DK2RT_CORPUS=1); fi
rust=0de64c1a01716e52fd7aad35e34c413812c40d646e4dd60a0a91f86950440e8f
if [[ -n $receipt ]]; then
    pins=$(python3 -IB - "$receipt" "$receipt_sha" "$1" "$root" <<'PY'
import hashlib, json, pathlib, re, sys
sys.path.insert(0, sys.argv[4])
from runtime.dense_q4.build_stack import reject_retired_build
raw = pathlib.Path(sys.argv[1]).read_bytes()
if hashlib.sha256(raw).hexdigest() != sys.argv[2]:
    raise SystemExit("wrong build receipt digest")
doc = json.loads(raw)
reject_retired_build(doc)
if raw != (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode():
    raise SystemExit("noncanonical build receipt")
if (doc["schema"] != "k2rt.kl1.stack.build.v1" or doc["mode"] != "capture"
        or doc["width"] != sys.argv[3] or doc["stack_abi"] != "1.3" or doc["image_count"] != 384
        or doc["deploy"] is not False or doc["device_qualified"] is not False
        or doc["builds"] != [doc["dense"]]*2
        or not all(re.fullmatch("[0-9a-f]{64}", doc[k]) for k in ("rust", "dense"))):
    raise SystemExit("wrong stack, width or rebuild")
print(doc["rust"], doc["dense"])
PY
    )
    read -r rust dense <<<"$pins"
fi
if [[ $# == 7 ]]; then
    hook=$(realpath -e "$7")
    [[ -f "$hook" ]]
    edition+=(-DK2RT_ACCEPT78 -include "$hook")
fi
mkdir -- "$6"
out=$(realpath -e "$6")
cd "$out"
sha256sum --strict -c <<PINS
0c4bf5b02e990027e0a8aa0b2d49285b90682b41c311b3ef760aefb3372deb33  $root/include/k2rt_flash.h
14451915ca70805349dd18da069242d7524775e20ca61eac17a29adedb0dc39d  $common/include/kunlun/k200.h
5287d3c31d5f58e7513147d16af1549ac18edd056698b551b73d6e6e958554bd  $common/lib/libkunlunk200.so.0
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $rt/libxpurt.so.1
e97dc7d2ce0f34df8d6584d1e9eb49e22344ce55c2cd2dcc9ff0e9ca88bff0f5  $rt/libxpuapi.so
$rust  $rt/libk2rt.so
$dense  $rt/libk2rt_dense_q4.so
3def41d9b0de2a8c806ccc61fdba16b050d022881a6117e30dbce36e6b9566c9  $gg/libggml-base.so.0
26589cc5e745cc34aab58cebdfc2ba97de80e3c69cc17d8bc940021340978a5c  $gg/libggml-cpu.so.0
PINS
mkdir h
while read -r hash file; do
    sed 's/\r$//' "$inc/$file" > "h/$file"
    echo "$hash  h/$file" | sha256sum --strict -c -
done < "$here/ggml.sha256"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -pthread -ffp-contract=off -fno-fast-math
       "-I$root/include" "-I$root/runtime/dense_q4" "-I$root/runtime/kv_cache/kl1"
       "-I$root/models/native_stack" -isystem h -isystem "$common/include")
for pass in a b; do
    mkdir "$pass"
    "${CXX:-c++}" "${flags[@]}" "${edition[@]}" -Wl,-z,defs,-z,now \
      "-Wl,-rpath-link,$rt:$common/lib:$gg" "$here/model.cpp" \
      -L"$rt" -l:libk2rt_dense_q4.so -L"$common/lib" -l:libkunlunk200.so.0 \
      -L"$gg" -l:libggml-cpu.so.0 -l:libggml-base.so.0 -ldl -o "$pass/k2rt-model"
done
cmp a/k2rt-model b/k2rt-model
sha256sum a/k2rt-model b/k2rt-model > SHA256SUMS
if [[ $# == 7 ]]; then sha256sum "$hook" > hook.sha256; fi
cat SHA256SUMS
