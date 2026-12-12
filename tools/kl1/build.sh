#!/usr/bin/env bash
# Offline host build and tests, no XPU device access.
set -euo pipefail
if [[ $# -ne 4 ]]; then
    echo 'usage: bash tools/kl1/build.sh IREE_TARBALLS KL1_IMAGES XRE_ROOT OUTPUT' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
frozen=$(realpath "$1")
images=$(realpath "$2")
sdk=$(realpath "$3")
mkdir -p "$4"
out=$(realpath "$4")
cd "$here/../.."
export PYTHONDONTWRITEBYTECODE=1
export K2RT_CODE_AUDIT=${K2RT_CODE_AUDIT:-0}
features=(--cfg 'feature="dispatch"')
case "${K2RT_ROWS16:-0}" in
    0) profile=fixed ;;
    1) profile=rows16; export K2RT_ROWS16=1; features+=(--cfg k2rt_rows16)
       python3 "$here/tests/test_rows.py"
       python3 "$here/tests/replay_rows.py" "$images" "$out/rows-replay.json" ;;
    *) echo 'K2RT_ROWS16 must be 0 or 1' >&2; exit 2 ;;
esac
case "$K2RT_CODE_AUDIT" in
    0) ;;
    1) features+=(--cfg 'feature="code_audit"') ;;
    *) echo 'K2RT_CODE_AUDIT must be 0 or 1' >&2; exit 2 ;;
esac
python3 "$here/tests/test_pack.py"
bash compiler/build_plan.sh "$out/plan" "$images"
bash "$here/build_hal.sh" "$frozen" "$images" "$out" --template "$out/plan/scheduled.mlir.in"
cmp "$out/plan/scheduled/quant.vmfb" "$out/quant.vmfb"
rustc -vV
rustc --edition=2021 -D warnings -O --crate-type=cdylib --crate-name=k2rt \
    "${features[@]}" runtime/lib.rs -o "$out/libk2rt.so"
cp "$here/trace.c" "$out/trace.c"
bash "$here/link.sh" "$out" "$sdk"
for executable in k2rt-kl1 k2rt-trace; do
    python3 "$here/../admission/inspect_kl1.py" "$profile" "$images" \
        --graph "$out/quant.vmfb" --host "$out/$executable" > "$out/admission-$executable.json"
done
bash "$here/tests/host.sh" "$out" "$sdk/include"
