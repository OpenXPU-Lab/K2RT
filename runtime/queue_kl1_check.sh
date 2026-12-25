#!/bin/sh
# Reproduce with the reviewed trace DSO, an audit-enabled Cargo cdylib,
# and the matching XRE SDK. Never run this script against a device.
set -eu
out=$(realpath "$1")
release=$(realpath "$2")
vendor=$(realpath "$3")
root=$(pwd)
tmp=$(mktemp -d)
fixture=$root/examples/digits/fixture/test-0000
cc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -Ibackends/kl1 runtime/queue_kl1.c \
   -L"$out" -lk2rt -lk2rt-kl1-trace -Wl,-rpath,'$ORIGIN' -Wl,-rpath-link,"$vendor/xre" \
   -o "$out/k2rt-queue-check"
sha256sum "$out/k2rt-queue-check" "$out/libk2rt.so" "$out/libk2rt-kl1-trace.so" "$vendor/xre/libxpurt.so.1" \
          runtime/queue_kl1.c runtime/queue_kl1_check.sh tools/kl1/tests/mock_xre.c "$fixture"/*
cmp "$release/libk2rt-kl1-trace.so" "$out/libk2rt-kl1-trace.so"
LD_LIBRARY_PATH="$out:$vendor/xre" ldd "$out/k2rt-queue-check" | tee "$out/queue.ldd"
grep -F "libk2rt.so => $out/libk2rt.so " "$out/queue.ldd"
grep -F "libxpurt.so.1 => $vendor/xre/libxpurt.so.1 " "$out/queue.ldd"
for i in 1 2; do
    python3 -B -c "import sys;sys.path.insert(0,'tools/kl1');import lower;print(lower.arithmetic($i).replace('internal void @qproject','void @q$i'))" >"$tmp/q$i.ll"
    clang -O2 -fPIC -Wno-override-module -c "$tmp/q$i.ll" -o "$tmp/q$i.o"
done
# Extend only the host double's stage counter. Keep its SDK argument,
# guard, allocation, code-tail, pending-stream and destructor assertions.
python3 -B - "$tmp/mock.c" <<'PY'
from pathlib import Path
import sys
s=Path('tools/kl1/tests/mock_xre.c').read_text()
for old,new in [
    ('++stage; return 0;', 'stage=(stage+1)%2; return 0;'),
    ('stage==2 || fault("second-arg")','(stage==0 && launched==4) || fault("second-arg")'),
    ('if (fault("launch")) return 77;', 'if (fault("launch") && launched==3) return 77;'),
    ('stage==1 && fault("second-arg")','stage==1 && launched==3 && fault("second-arg")'),
]:
    assert s.count(old)==1,old
    s=s.replace(old,new)
Path(sys.argv[1]).write_text(s)
PY
cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -isystem "$vendor/xtcl/include" -I"$release" -Iinclude -Itools/kl1/tests \
    -shared "$tmp/mock.c" "$tmp/q1.o" "$tmp/q2.o" -Wl,-z,defs -Wl,-soname,libxpurt.so.1 -o "$tmp/libxpurt.so.1"
export LD_LIBRARY_PATH="$tmp:$out"
ldd "$out/k2rt-queue-check" | grep -F "libxpurt.so.1 => $tmp/libxpurt.so.1 "
for mode in audit batch tail bind guard free first-arg second-arg launch wait upload download; do
    mkdir "$tmp/$mode"
    cd "$tmp/$mode"
    set --
    if [ "$mode" = audit ]; then set -- --audit-only; fi
    rc=0
    K2RT_TEST_FAULT="$mode" "$out/k2rt-queue-check" "$@" "$fixture" tmp.bin y.bin >stdout 2>stderr || rc=$?
    echo "$mode rc=$rc"
    cat stdout stderr
    test -s xre.csv
    if [ "$mode" = batch ]; then
        test "$rc" = 0
        cmp tmp.bin "$fixture/tmp.expected"
        cmp y.bin "$fixture/y.expected"
        sha256sum tmp.bin y.bin
    else
        test ! -e tmp.bin && test ! -e y.bin
        if [ "$mode" = audit ]; then test "$rc" = 0; else test "$rc" = 1; fi
    fi
    mkdir -p "$out/mock/$mode"
    cp xre.csv stdout stderr "$out/mock/$mode/"
    if [ "$mode" = batch ]; then cp tmp.bin y.bin "$out/mock/$mode/"; fi
done
