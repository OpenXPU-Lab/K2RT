#!/bin/bash
# Arguments: archived SDK root, packed v2 release, codegen gate evidence, private output.
set -euo pipefail
umask 077
vendor=$(realpath "$1")
runtime=$(realpath "$2")
gate=$(realpath "$3")
out=$(realpath "$4")
cd "$(dirname "$0")/../../.."
src=compiler/packed/admission
rel="$out/release"
mock="$out/mock"
mkdir "$rel" "$mock"
echo "a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5  $vendor/xtcl/include/xpu/runtime.h
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $vendor/xre/libxpurt.so.1
4e6751ac40125e882c67f70b4e878709f3fea52c31ccdd8ba8e96cefdaa18288  $runtime/libk2rt.so
560e5579b031543c46aa57d4462a9a17a7170c6202b58434b24b499f524439f6  tensor/packed/project.xpu
f5625703470a1e217ca7786c6ef752d7828e1e589b2b17dd40e2b10bdac0fcd4  $runtime/bonsai.ptq
be567cd5b1a6352d6f7269ff0bc1d45f5d0396fd6ef9a932d9ffa01afc5af844  $runtime/ptq.bin
8462e4d9f8e7ce213469a25767868e14974daab6cd88e7d776ead10f820edd37  $runtime/x.bin
2e7c0926c8a373fe11d176f2314fb2098e444ee6361e52567d8aeae55c460b83  $runtime/expected.bin
4182de6f692efa3b9dd9baa4372b791187545b6b87ad0f3b0cd6033299855e25  $gate/kernel.bin
b2dfe3fa958d0b93d5268fde609ca089e3443c6a10c8790c10ca886e066cc233  $gate/arithmetic.ll
26ba125c0e3920f33647387c163236ec651ff3ca5e6eeaa2370fece7e93225d2  backends/kl1/xre.c
e5fc6d8b28d2206d187e7a9044aaf1aeb79c50e718966736c911fa0ed81b37ef  tools/kl1/trace.c" | sha256sum -c -
cp "$runtime"/{libk2rt.so,ptq.bin,x.bin,expected.bin,bonsai.ptq} "$rel/"
cp "$gate/kernel.bin" "$rel/llvm.bin"
cc=(gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -Ibackends/kl1 -isystem "$vendor/xtcl/include")
wrap=()
for name in malloc free set_device stream_create stream_destroy memcpy wait create_cl_func launch_config launch_argument_set launch_async; do
    wrap+=("-Wl,--wrap=xpu_$name")
done
bin="$rel/k2rt-codegen"
"${cc[@]}" -DK2RT_COPY_ONLY=1 -DK2RT_FIXED_PD=1 "$src/gate.c" backends/kl1/xre.c tools/kl1/trace.c \
    "${wrap[@]}" -L"$rel" -lk2rt -L"$vendor/xre" -l:libxpurt.so.1 -l:libcrypto.so.3 -pthread \
    -Wl,-rpath,'$ORIGIN' -Wl,-z,defs -o "$bin"
sha256sum "$rel"/* "$src"/*.{py,c,cpp,sh} compiler/packed/transport.xpu tensor/packed/host/emulate.cpp include/k2rt{,_buffer,_dispatch}.h backends/kl1/{internal.h,xre.c} tools/kl1/trace.c > "$out/hashes.txt"
readelf -d "$bin" | grep -E 'NEEDED|RUNPATH'
nm -D --undefined-only "$bin" | awk '$2~/^xpu_/{print $2}' | LC_ALL=C sort > "$out/xre-imports.txt"
printf '%s\n' xpu_create_cl_func xpu_current_device xpu_device_get_attr xpu_free xpu_launch_argument_set \
    xpu_launch_async xpu_launch_config xpu_malloc xpu_memcpy xpu_set_device xpu_stream_create \
    xpu_stream_destroy xpu_wait | diff -u - "$out/xre-imports.txt"
LD_LIBRARY_PATH="$vendor/xre" ldd -r "$bin" | tee "$out/release.ldd"
grep -F "libxpurt.so.1 => $vendor/xre/libxpurt.so.1 " "$out/release.ldd"
grep -F "libk2rt.so => $rel/libk2rt.so " "$out/release.ldd"
mkdir -p "$mock/xpu/kernel"
: > "$mock/xpu/kernel/cluster_header.h"
g++ -std=c++11 -fPIC -O2 -ffp-contract=off -DK2RT_HOST_TRANSPORT=1 -DPACKED_BITS=1 \
    -c tensor/packed/host/emulate.cpp -o "$mock/ptq.o"
g++ -std=c++11 -fPIC -O2 -ffp-contract=off -I"$mock" -c "$src/emulate.cpp" -o "$mock/llvm.o"
clang -fPIC -O2 -Wno-override-module -ffp-contract=off -c "$gate/arithmetic.ll" -o "$mock/arithmetic.o"
"${cc[@]}" -shared -fPIC "$src/mock.c" "$mock"/{ptq,llvm,arithmetic}.o -Wl,-z,defs \
    -Wl,-soname,libxpurt.so.1 -o "$mock/libxpurt.so.1"
export LD_LIBRARY_PATH="$mock:$rel"
ldd -r "$bin" | tee "$out/mock.ldd"
grep -F "libxpurt.so.1 => $mock/libxpurt.so.1 " "$out/mock.ldd"
GATE_RELEASE="$rel" python3 -B "$src/test_gate.py" -v
for kind in ptq llvm; do
    for mode in audit run warm; do
        folder="$mock/$kind-$mode"
        mkdir "$folder"
        (cd "$folder"; PACKED_FAULT='' "$bin" "$mode" "$kind" > stdout)
    done
done
