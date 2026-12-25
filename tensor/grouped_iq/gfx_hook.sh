#!/bin/bash
set -euo pipefail
src=$PWD
cd /out
cp /control/grid.bin .
opts=()
if [ "$1" = attach ]; then
    sdk="${K2RT_SDK_ROOT:?set K2RT_SDK_ROOT}"/xre/so
    cat >/tmp/init.c <<'C'
#include <stdlib.h>
#include <unistd.h>
__attribute__((constructor)) static void init(void){
    setenv("IQ_FAULT",access("corrupt",F_OK)?"":"result",1);
}
C
    gcc -fPIC -shared -isystem /header /tmp/init.c /harness/mock.c /test-sdk/q.o -lstdc++ -Wl,-z,defs -Wl,-soname,libxpurt.so.1 -o "$sdk/libxpurt.so.1"
    cp /control/{iq2.bin,libk2rt.so,k2rt-iq2-full} .
    chmod 700 k2rt-iq2-full
    opts=(-include /control/attach.h)
fi
export LD_LIBRARY_PATH=/control:/test-sdk IQ_FAULT=''
gcc -std=gnu11 -Wall -Wextra -Werror -O2 -ffp-contract=off -pthread -I/control -I"$src" \
    "$src/gfx_hook.c" -L/control -lk2rt_iq_grouped "${opts[@]}" -o /tmp/check
/tmp/check
for i in request arena result; do cmp "$i.bin" "/replay/full-$i.bin"; done
cat hook.json
sha256sum request.bin arena.bin result.bin
if [ "$1" = attach ]; then
    cmp y.bin published.bin
    cmp y.bin result.bin
    cat child.json
    PYTHONPATH=/control python3 -BS -c 'from graph_sum import validate_sum;from pathlib import Path;print(validate_sum(Path.cwd()))'
    ulimit -c 0
    for variant in bad_weight bad_scale bad_result;do
        mkdir "$variant"
        (
            cd "$variant"
            cp ../grid.bin ../libk2rt.so ../k2rt-iq2-full ../iq2.bin .
            if [ "$variant" = bad_result ]; then touch corrupt; fi
            if TEST_IQ="$variant" /tmp/check;then exit 1;fi
            test ! -f published.bin
            test ! -f receipt.json
            test -s child.json
            if [ "$variant" != bad_result ];then
                ! grep -q '^launch,' xre.csv
            else
                test "$(grep -c '^launch,' xre.csv)" = 1
            fi
            echo "PASS $variant explicit failure, nothing published"
        )
    done
fi
