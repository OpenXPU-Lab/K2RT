#!/bin/sh
# Offline host control; run from the project root. No device access.
set -eu
out=$1
lib=$(realpath "$2")
vendor=$(realpath "$3")
mkdir "$out"
out=$(realpath "$out")
tmp=$(mktemp -d)
for i in 1 2; do
    python3 -B -c "import sys;sys.path.insert(0,'tools/kl1');import lower;print(lower.arithmetic($i).replace('internal void @qproject','void @q$i'))" >"$tmp/q$i.ll"
    clang -O2 -fPIC -Wno-override-module -c "$tmp/q$i.ll" -o "$tmp/q$i.o"
done
cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -isystem "$vendor/xtcl/include" -I"$lib" -Iinclude \
    -shared tools/kl1/tests/mock_xre.c "$tmp/q1.o" "$tmp/q2.o" -Wl,-z,defs -Wl,-soname,libxpurt.so.1 \
    -o "$tmp/libxpurt.so.1"
export LD_LIBRARY_PATH="$tmp:$lib"
unset LD_PRELOAD
ldd "$lib/libk2rt-kl1.so" | tee "$out/ldd.log"
grep -F "libxpurt.so.1 => $tmp/libxpurt.so.1 " "$out/ldd.log"
grep -F "libk2rt.so => $lib/libk2rt.so " "$out/ldd.log"
sha256sum "$lib/libk2rt-kl1.so" "$lib/libk2rt.so" "$lib/qimages.h" \
    tools/kl1/tests/mock_xre.c tensor/matmul_integer.c frameworks/opencl/*.*
python3 -B frameworks/opencl/check.py "$out" "$lib" "$vendor"
d=$out/1x4x3
cc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -Itensor -Ibackends/kl1 -Iframeworks/opencl \
    "$d/mm.c" tensor/matmul_integer.c frameworks/opencl/fixture.c -L"$lib" -lk2rt-kl1 \
    -Wl,-rpath,'$ORIGIN' -Wl,-rpath-link,"$lib" -Wl,-rpath-link,"$vendor/xre" -o "$d/k2rt-opencl-mm"
for route in native hal; do
    "$d/k2rt-opencl-mm" "$route" "$d/a.bin" "$d/b.bin" "$d/cli-$route.bin"
    cmp "$d/cli-$route.bin" "$d/expected.bin"
done
sha256sum "$d/k2rt-opencl-mm" "$d/mm.c" "$d/mm.ll" "$d/manifest.json" "$d/"*.bin
LD_LIBRARY_PATH="$lib:$vendor/xre" ldd "$d/k2rt-opencl-mm"
