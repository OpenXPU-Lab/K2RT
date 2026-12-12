#!/usr/bin/env bash
# Offline verification. All inputs read-only. Never run the SDK worker.
set -euo pipefail
export HOME=/tmp PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=/torch-env
export LD_LIBRARY_PATH=/tmp/mock:/torch-env/torch/lib
cd /src
mkdir /tmp/mock
cp /fixed/libk2rt-kl1.so /card/mock/{libk2rt.so,libk2rt_card.so,k2rt-card-worker} /tmp/mock/
if [[ ${1:-} == --resident ]]; then
    cp /resident/mock/{libk2rt.so,libk2rt_tensor.so,k2rt-tensor-worker} /tmp/mock/
    chmod +x /tmp/mock/k2rt-tensor-worker
    grep -aq K2RT_MOCK_FAIL /tmp/mock/k2rt-tensor-worker
fi
chmod +x /tmp/mock/k2rt-card-worker
grep -aq K2RT_MOCK_FAIL /tmp/mock/k2rt-card-worker
for n in 1 2; do
    python3 -B -c "import sys;sys.path.insert(0,'tools/kl1');import lower;print(lower.arithmetic($n).replace('internal void @qproject','void @q$n'))" >"/tmp/q$n.ll"
    clang -O2 -fPIC -Wno-override-module -c "/tmp/q$n.ll" -o "/tmp/q$n.o"
done
cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -isystem /headers -I/fixed -Iinclude -shared tools/kl1/tests/mock_xre.c /tmp/q1.o /tmp/q2.o -Wl,-z,defs -Wl,-soname,libxpurt.so.1 -o /tmp/mock/libxpurt.so.1
t=frameworks/torch
p=/tmp/mock/k2rt_torch.so
if [[ ${1:-} == --verify-existing ]]; then
    cp /out/k2rt_torch.so "$p"
    mkdir /out/recheck
    python3 -Bu "$t/check_card_faults.py" /out/recheck
    exit
fi
if [[ ${2:-} == --recheck ]]; then
    cp /prior/k2rt_torch.so "$p"
else
    python3 -B "$t/build.py" /tmp/mock "$p"
fi
cp "$p" /out/
ldd -r "$p" | tee /out/ldd.log
if grep -E 'not found|undefined symbol' /out/ldd.log; then exit 1; fi
grep -F 'libxpurt.so.1 => /tmp/mock/libxpurt.so.1 ' /out/ldd.log
sha256sum /tmp/mock/* /fixed/qimages.h /headers/xpu/runtime.h /torch-env/torch/{version.py,_C*.so,lib/libtorch_cpu.so,lib/libc10.so,lib/libtorch.so} "$t/"*.{py,cpp,h,sh} include/k2rt*.h tensor/matmul_integer.{h,c} tools/kl1/tests/mock_xre.c > /out/inputs.sha256
if [[ ${1:-} == --resident ]]; then
    sha256sum examples/torch_mlp/*.py /upstream/{LICENSE,feed_forward.py} >> /out/inputs.sha256
    python3 -Bu "$t/check_resident.py" "$p" /out
    python3 -Bu examples/torch_mlp/run.py "$p" /model /upstream /out
    python3 -Bu examples/torch_mlp/verify.py /out
    python3 -Bu "$t/check_resident_faults.py" /out
fi
python3 -B "$t/check.py" "$p"
python3 -B "$t/check_mm.py" "$p" examples/digits/fixture/test-0002 /tmp/mm.bin
python3 -B "$t/check_mm_faults.py" "$p" /tmp/mock/libxpurt.so.1
python3 -Bu "$t/check_card_faults.py" /out
