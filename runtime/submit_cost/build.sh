#!/usr/bin/env bash
# CPU only. Run in source root in the pinned offline image. See README.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
here=runtime/submit_cost
mkdir /out/release /out/host
gcc --version
echo 'a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5  /vendor/xtcl/include/xpu/runtime.h
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  /vendor/xre/libxpurt.so.1
d6c0b431bd7b8e7efb2733608880189571fef2bd4a078363a2c90a2cb604088b  /profile/qimages.h
4e6751ac40125e882c67f70b4e878709f3fea52c31ccdd8ba8e96cefdaa18288  /scheduler/release/libk2rt.so
4e705719a600f850c914e367a314cea8c44e39a5348783a3b268d4a42ab43d60  /scheduler/mock/libxpurt.so.1
26ba125c0e3920f33647387c163236ec651ff3ca5e6eeaa2370fece7e93225d2  backends/kl1/xre.c' | sha256sum -c -
python3 -B - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,'tests/conformance')
from replay import fixture,sha,require
p=Path('examples/digits/fixture/test-0000')
blobs={name:(p/name).read_bytes() for name in ('x.bin','w1.bin','shifts.bin','w2.bin','tmp.expected','y.expected')}
require(sha(b''.join(blobs.values()))=='f84c7c2fc6a6ff11de152922514dfc19cc3d977c7cfb72b47d8aff9c08a13f0a','fixture')
require(fixture(p)==(blobs['tmp.expected'],blobs['y.expected']),'oracle')
with Path('/out/fixture.h').open('x') as f:
    for name,data in blobs.items():
        print('static const unsigned char '+name.replace('.','_')+'[] = {'+','.join(map(str,data))+'};',file=f)
PY
cp /scheduler/release/libk2rt.so /out/release/
bin=/out/release/k2rt-submit
set -x
gcc -std=c11 -Wall -Wextra -Werror -O2 -Iinclude -Ibackends/kl1 -I/profile -I/out -isystem /vendor/xtcl/include \
    -DK2RT_FIXED_PD=1 -DK2RT_CODE_AUDIT=1 "$here/submit.c" "$here/probe.c" backends/kl1/xre.c \
    -L/out/release -lk2rt -L/vendor/xre -l:libxpurt.so.1 -pthread -Wl,-z,defs -Wl,-rpath,'$ORIGIN' \
    -Wl,--wrap=xpu_current_device,--wrap=xpu_launch_config,--wrap=xpu_launch_argument_set,--wrap=xpu_launch_async -o "$bin"
set +x
LD_LIBRARY_PATH=/vendor/xre ldd -r "$bin" | tee /out/sdk.ldd
grep -F 'libxpurt.so.1 => /vendor/xre/libxpurt.so.1 ' /out/sdk.ldd
grep -F 'libk2rt.so => /out/release/libk2rt.so ' /out/sdk.ldd
if grep -Eq 'not found|undefined symbol' /out/sdk.ldd; then exit 1; fi
sha256sum /out/release/* /out/fixture.h "$here"/*.{h,c,py,sh} backends/kl1/{internal.h,xre.c} include/{k2rt.h,k2rt_queue.h} examples/digits/fixture/test-0000/*
export LD_LIBRARY_PATH=/scheduler/mock:/out/release
ldd -r "$bin" | grep -F 'libxpurt.so.1 => /scheduler/mock/libxpurt.so.1 '
K2RT_SUBMIT_MOCK=/out/host python3 -B "$here/test_submit.py"
