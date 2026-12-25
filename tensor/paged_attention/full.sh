#!/bin/bash
set -euo pipefail
umask 077
src=$PWD
cd /src
echo "a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5  /sdk/xtcl/include/xpu/runtime.h
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  /sdk/xre/libxpurt.so.1
20ff8ec60ea1db061b2557c625f04de121d4c5751636e34766a49c469240b59b  /runtime/libk2rt.so
f5991f0ef68da6ee699562cfcee13e9db82c7985972af575bb50b8975c827428  /kernel/attention.bin
e2b78239a4cfb1f190bbac130cfd205274dc89f96727586644eb597104fb51bd  $src/attention.xpu" |sha256sum -c -
python3 -c 'print("static const unsigned char image[]={"+",".join(map(str,open("/kernel/attention.bin","rb").read()))+"};")' >/tmp/image.inc
sed 's/events\[1024\]/events[8192]/' tools/kl1/trace.c >/tmp/trace.c
grep -F 'events[8192]' /tmp/trace.c
cc=(gcc -std=c11 -O2 -Wall -Wextra -Werror -fPIC -Iinclude -Ibackends/kl1 -I/tmp -isystem /sdk/xtcl/include)
wrap=()
for name in malloc free set_device stream_create stream_destroy memcpy wait create_cl_func launch_config launch_argument_set launch_async; do
    wrap+=("-Wl,--wrap=xpu_$name")
done
g++ -std=c++17 -fPIC -O2 -ffp-contract=off -DK2RT_HOST_TRANSPORT -c "$src/emulate.cpp" -o /tmp/q.o
for mode in sdk mock; do
    dir=/out/$mode
    mkdir "$dir"
    cp /runtime/libk2rt.so "$dir/"
    if [[ $mode == sdk ]];then
        back=(-L/sdk/xre -l:libxpurt.so.1)
    else
        back=("$src/full_mock.c" /tmp/q.o -lstdc++)
    fi
    "${cc[@]}" -DK2RT_COPY_ONLY=1 -DK2RT_FIXED_PD=0 "$src/full.c" backends/kl1/xre.c /tmp/trace.c \
        -shared "${wrap[@]}" -L"$dir" -lk2rt "${back[@]}" -l:libcrypto.so.3 -pthread \
        -Wl,-rpath,'$ORIGIN' -Wl,-z,defs -o "$dir/libk2rt_pa.so"
    "${cc[@]}" "$src/audit.c" -L"$dir" -lk2rt_pa -Wl,-rpath,'$ORIGIN' -Wl,-rpath-link,/sdk/xre -o "$dir/pa-audit"
    LD_LIBRARY_PATH="$dir:/sdk/xre" ldd -r "$dir/pa-audit" | tee "/out/$mode.ldd"
    nm -D --undefined-only "$dir/libk2rt_pa.so" | grep xpu_ || true
    sha256sum "$dir"/*
done
if grep -E 'libxpu|not found|undefined symbol' /out/mock.ldd; then exit 1;fi
g++ -std=c++17 -DK2RT_HOST_TRANSPORT -ffp-contract=off -O2 -Wall -Wextra -Werror "$src/full_test.cpp" \
    -L/out/mock -Wl,-rpath,/out/mock -lk2rt_pa -o /tmp/probe
mkdir /out/audit /out/check
(cd /out/audit; /out/mock/pa-audit)
(cd /out/check; /tmp/probe)
for fault in arg late wait guard readonly upload download; do
    mkdir "/out/$fault"
    (cd "/out/$fault"; rc=0; PA_FAULT=$fault /tmp/probe || rc=$?; test "$rc" = 1; test ! -e pa.json)
done
python3 -B "$src/full_build.py" /tmp/object /src /sdk/xre --object-only
sha256sum "$src"/full* "$src"/{bridge.hpp,paged.hpp,audit.c,emulate.cpp} /tmp/trace.c /tmp/object/run.o
