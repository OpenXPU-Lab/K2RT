#!/bin/bash
# Arguments: archived SDK root, scheduler release, packed evidence, external PTQ slice, private output.
set -euo pipefail
umask 077
vendor=$(realpath "$1")
runtime=$(realpath "$2")
packed=$(realpath "$3")
sample=$(realpath "$4")
out=$(realpath "$5")
cd "$(dirname "$0")/../../.."
src=tensor/packed/host
rel="$out/release"
mock="$out/mock"
mkdir "$rel" "$mock"
echo "a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5  $vendor/xtcl/include/xpu/runtime.h
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $vendor/xre/libxpurt.so.1
4e6751ac40125e882c67f70b4e878709f3fea52c31ccdd8ba8e96cefdaa18288  $runtime/libk2rt.so
560e5579b031543c46aa57d4462a9a17a7170c6202b58434b24b499f524439f6  tensor/packed/project.xpu
f5625703470a1e217ca7786c6ef752d7828e1e589b2b17dd40e2b10bdac0fcd4  $sample" | sha256sum -c -
cp "$runtime/libk2rt.so" "$packed"/{ptq,i4,x,expected,repacked-i4}.bin "$rel/"
cp "$sample" "$rel/bonsai.ptq"
cc=(gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -Ibackends/kl1 -isystem "$vendor/xtcl/include")
wrap=()
for name in malloc free set_device stream_create stream_destroy memcpy wait create_cl_func launch_config launch_argument_set launch_async; do
    wrap+=("-Wl,--wrap=xpu_$name")
done
bin="$rel/k2rt-packed"
"${cc[@]}" -DK2RT_COPY_ONLY=1 -DK2RT_FIXED_PD=1 "$src/packed.c" backends/kl1/xre.c tools/kl1/trace.c \
    "${wrap[@]}" -L"$rel" -lk2rt -L"$vendor/xre" -l:libxpurt.so.1 -l:libcrypto.so.3 -pthread \
    -Wl,-rpath,'$ORIGIN' -Wl,-z,defs -o "$bin"
sha256sum "$rel"/* "$src"/* include/k2rt{,_buffer,_dispatch}.h backends/kl1/{internal.h,xre.c} tools/kl1/trace.c > "$out/hashes.txt"
readelf -d "$bin" | grep -E 'NEEDED|RUNPATH'
nm -D --undefined-only "$bin" | awk '$2~/^xpu_/{print $2}' | LC_ALL=C sort > "$out/xre-imports.txt"
printf '%s\n' xpu_create_cl_func xpu_current_device xpu_device_get_attr xpu_free xpu_launch_argument_set \
    xpu_launch_async xpu_launch_config xpu_malloc xpu_memcpy xpu_set_device xpu_stream_create \
    xpu_stream_destroy xpu_wait | diff -u - "$out/xre-imports.txt"
LD_LIBRARY_PATH="$vendor/xre" ldd "$bin" | tee "$out/release.ldd"
grep -F "libxpurt.so.1 => $vendor/xre/libxpurt.so.1 " "$out/release.ldd"
grep -F "libk2rt.so => $rel/libk2rt.so " "$out/release.ldd"
for b in 1 4; do
    g++ -std=c++11 -fPIC -O2 -ffp-contract=off -DK2RT_HOST_TRANSPORT=1 -DPACKED_BITS=$b \
        -c "$src/emulate.cpp" -o "$mock/$b.o"
done
"${cc[@]}" -shared -fPIC "$src/mock.c" "$mock"/{1,4}.o -Wl,-z,defs \
    -Wl,-soname,libxpurt.so.1 -o "$mock/libxpurt.so.1"
export LD_LIBRARY_PATH="$mock:$rel"
ldd "$bin" | tee "$out/mock.ldd"
grep -F "libxpurt.so.1 => $mock/libxpurt.so.1 " "$out/mock.ldd"
PACKED_RELEASE="$rel" python3 -B "$src/test_host.py" -v
for kind in ptq i4; do
    for mode in audit run; do
        folder="$mock/$kind-$mode"
        mkdir "$folder"
        (cd "$folder"; PACKED_FAULT='' "$bin" "$mode" "$kind" > stdout)
    done
done
