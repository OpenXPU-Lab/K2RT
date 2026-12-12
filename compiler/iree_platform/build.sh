#!/bin/bash
# Container-only offline build and validation. No SDK worker is mounted.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd /src/compiler/iree_platform
sha256sum /runtime.tgz /plan.json /mock/{libk2rt_tensor.so,libk2rt.so,k2rt-tensor-worker} *.py *.c > /out/inputs.sha256
tar -C /tmp -xzf /runtime.tgz
rt=/tmp/iree/iree-3.12.0
gen=/tmp/iree/build/iree
iree-compile --version | tee /out/compiler.txt
grep -q 2b05c5dbb2f2ecb27c0d3941e80ee8d2f16e890d /out/compiler.txt
python3 -B compile.py /plan.json /out
clang -std=gnu11 -O3 -DNDEBUG -fPIC -fvisibility=hidden -DIREE_ALLOCATOR_SYSTEM_CTL=iree_allocator_libc_ctl \
  -Werror=incompatible-pointer-types -Werror=implicit-function-declaration -I/out -I/src/include \
  -I"$rt" -I"$gen" -I"$rt/runtime/src" -I"$gen/runtime/src" -I"$gen/runtime/src/iree/schemas" \
  -I"$gen/runtime/src/iree/base/internal/flatcc" -I"$rt/third_party/flatcc/include" \
  -shared hal.c /tmp/iree/build/libiree.a -L/mock -lk2rt_tensor -pthread -ldl -lm \
  -Wl,-rpath,'$ORIGIN',-z,now,-z,defs,--exclude-libs,ALL -o /out/libk2rt_iree_ffn.so
nm -D /out/libk2rt_iree_ffn.so > /out/symbols
export LD_LIBRARY_PATH=/mock
ldd -r /out/libk2rt_iree_ffn.so | tee /out/dependencies.log
python3 -Bu run.py /mock /model /upstream /out --offline
