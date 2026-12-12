#!/bin/bash
# Offline, private single-shot harness. Never include the capture in the public SDK.
set -euo pipefail
umask 077
vendor=/sdk
runtime=/runtime
out=/out
cd /src
src=tensor/grouped_iq
gen=/out/generated
mkdir "$gen"
python3 -B "$src/full_source.py" "$gen"
rel="$out/private"
mock="$out/mock"
mkdir "$rel" "$mock"
echo "a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5  $vendor/xtcl/include/xpu/runtime.h
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $vendor/xre/libxpurt.so.1
20ff8ec60ea1db061b2557c625f04de121d4c5751636e34766a49c469240b59b  $runtime/libk2rt.so
78244e5168f414d7c56bab17536931914924b132268dd249ca9c38ce81aeba64  $src/project.xpu" | sha256sum -c -
cp "$runtime/libk2rt.so" /kernel/iq2.bin "$rel/"
for f in request arena result; do cp "/replay/full-$f.bin" "$rel/$f.bin"; done
cc=(gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -Ibackends/kl1 -isystem "$vendor/xtcl/include")
wrap=()
for name in malloc free set_device stream_create stream_destroy memcpy wait create_cl_func launch_config launch_argument_set launch_async; do
    wrap+=("-Wl,--wrap=xpu_$name")
done
bin="$rel/k2rt-iq2-full"
"${cc[@]}" -DK2RT_COPY_ONLY=1 -DK2RT_FIXED_PD=0 "$gen/single.c" backends/kl1/xre.c tools/kl1/trace.c \
    "${wrap[@]}" -L"$rel" -lk2rt -L"$vendor/xre" -l:libxpurt.so.1 -l:libcrypto.so.3 -pthread \
    -Wl,-rpath,'$ORIGIN' -Wl,-z,defs -o "$bin"
sha256sum "$rel"/* "$src"/* "$gen"/* include/k2rt{,_buffer,_dispatch}.h backends/kl1/{internal.h,xre.c} tools/kl1/trace.c > "$out/hashes.txt"
readelf -d "$bin" | grep -E 'NEEDED|RUNPATH'
nm -D --undefined-only "$bin" | awk '$2~/^xpu_/{print $2}' | LC_ALL=C sort > "$out/xre-imports.txt"
printf '%s\n' xpu_create_cl_func xpu_current_device xpu_device_get_attr xpu_free xpu_launch_argument_set \
    xpu_launch_async xpu_launch_config xpu_malloc xpu_memcpy xpu_set_device xpu_stream_create \
    xpu_stream_destroy xpu_wait | diff -u - "$out/xre-imports.txt"
LD_LIBRARY_PATH="$vendor/xre" ldd "$bin" | tee "$out/release.ldd"
grep -F "libxpurt.so.1 => $vendor/xre/libxpurt.so.1 " "$out/release.ldd"
grep -F "libk2rt.so => $rel/libk2rt.so " "$out/release.ldd"
g++ -std=c++17 -fPIC -O2 -ffp-contract=off -DK2RT_HOST_TRANSPORT=1 \
    -c "$src/emulate.cpp" -o "$mock/q.o"
"${cc[@]}" -shared -fPIC "$gen/mock.c" "$mock/q.o" -lstdc++ -Wl,-z,defs \
    -Wl,-soname,libxpurt.so.1 -o "$mock/libxpurt.so.1"
export LD_LIBRARY_PATH="$mock:$rel"
ldd "$bin" | tee "$out/mock.ldd"
grep -F "libxpurt.so.1 => $mock/libxpurt.so.1 " "$out/mock.ldd"
IQ_RELEASE="$rel" python3 -B "$gen/test_host.py" -v
for kind in iq2full; do
    for mode in audit run; do
        folder="$mock/$kind-$mode"
        mkdir "$folder"
        (cd "$folder"; IQ_FAULT='' "$bin" "$mode" "$kind" > stdout)
    done
done
