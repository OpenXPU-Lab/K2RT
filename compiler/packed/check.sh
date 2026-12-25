#!/usr/bin/env bash
# Offline verification only. All inputs are read-only. OUT must not exist.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
tools=$(realpath "$1")
sample=$(realpath "$2")
catalog=$(realpath "$3")
placement=$(realpath "$4")
mkdir "$5"
out=$(realpath "$5")
cd "$(dirname "$0")"
exec > >(tee "$out/check.log") 2>&1
iree-compile --version
clang --version
sha256sum *.py *.mlir *.xpu check.sh ../../tensor/packed/{oracle,replay}.py \
    ../placement/gguf_plan.py ../placement/capacity.py ../../frameworks/ggml/placement_fields.py ../../tools/kl1/extract_image.py \
    "$tools/xtdk/bin/"{clang-10,lld,xpu-crt.xpu,xpu-kernel.t,llvm-objdump}
python3 test_lower.py
python3 test_catalog.py "$catalog" "$placement"
for input in gate down down_i4; do
    python3 compile.py "$input.mlir" "$out/$input" --toolchain "$tools"
done
python3 compile.py "$catalog" "$out/catalog" --placement "$placement" --toolchain "$tools"
for dir in "$out/gate" "$out/down" "$out/down_i4" "$out/catalog/ptq_5120x6144"; do
    python3 verify.py "$dir" "$sample"
done
python3 - "$out" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
models = {5120:root/"gate", 17408:root/"down", 6144:root/"catalog/ptq_5120x6144"}
kernels = set()
plans = list((root/"catalog").glob("ptq_*/plan.json"))
assert len(plans) == 8
for path in plans:
    plan = json.loads(path.read_text())
    peer = models[plan["k"]]
    for name in ("kernel.bin", "arithmetic.ll"):
        assert (path.parent/name).read_bytes() == (peer/name).read_bytes()
    kernels.add(plan["sha256"]["kernel.bin"])
assert len(kernels) == 3
print("PASS eight catalog shapes, three byte-distinct PTQ kernels and one independent INT4 kernel")
PY
