#!/bin/bash
# Offline build in Linux. The mock shares the same code and uses distinct fixture hashes.
set -euo pipefail
umask 077
vendor=$(realpath "$1")
runtime=$(realpath "$2")
gate=$(realpath "$3")
out=$(realpath "$4")
cd "$(dirname "$0")/../../.."
src=compiler/packed/full_layer
ref=examples/bonsai
prior=compiler/packed/admission
base=tensor/packed/host
rel="$out/release"
mock="$out/mock"
mkdir "$rel" "$mock"
echo "a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5  $vendor/xtcl/include/xpu/runtime.h
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $vendor/xre/libxpurt.so.1
4e6751ac40125e882c67f70b4e878709f3fea52c31ccdd8ba8e96cefdaa18288  $runtime/libk2rt.so
560e5579b031543c46aa57d4462a9a17a7170c6202b58434b24b499f524439f6  tensor/packed/project.xpu
e08ac3ca36e5ee60c51f6e558c974a6c0e4130d63872a0686daac40d8c81cf9f  $ref/gate.c
a90ad2de15849ec98a140c5019c73344b7cb131348ac3224fedcff365aab2372  $ref/pins.h
e126e65e7afa32f6bae49e9e10287d5ededd7f7ed7418e53113f362e7936821b  $ref/mock_fixture.py
f9137477672b3438be8c9714d3dec9681b1cabd8e4774b821d4a7c94faf7a599  $prior/mock.c
df5d31618748e7c88820e791e0ad855e0df7ea6e3ec5c738370e345a19de758b  $prior/emulate.cpp
4182de6f692efa3b9dd9baa4372b791187545b6b87ad0f3b0cd6033299855e25  $runtime/llvm.bin
b2dfe3fa958d0b93d5268fde609ca089e3443c6a10c8790c10ca886e066cc233  $gate/arithmetic.ll
26ba125c0e3920f33647387c163236ec651ff3ca5e6eeaa2370fece7e93225d2  backends/kl1/xre.c
e5fc6d8b28d2206d187e7a9044aaf1aeb79c50e718966736c911fa0ed81b37ef  tools/kl1/trace.c
be567cd5b1a6352d6f7269ff0bc1d45f5d0396fd6ef9a932d9ffa01afc5af844  $runtime/ptq.bin
8462e4d9f8e7ce213469a25767868e14974daab6cd88e7d776ead10f820edd37  $runtime/x.bin
f5625703470a1e217ca7786c6ef752d7828e1e589b2b17dd40e2b10bdac0fcd4  $runtime/bonsai.ptq" | sha256sum -c -
cp "$runtime"/{libk2rt.so,ptq.bin,llvm.bin,x.bin} "$rel/"
cp "$ref/pins.h" "$out/"
patch --batch --fuzz=0 --output="$out/gate.c" "$ref/gate.c" < "$src/gate.patch"
sed 's/events\[1024\]/events[12000]/' tools/kl1/trace.c > "$out/trace.c"
cc=(gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -Iinclude -Ibackends/kl1 -isystem "$vendor/xtcl/include")
wrap=()
for name in malloc free set_device stream_create stream_destroy memcpy wait create_cl_func launch_config launch_argument_set launch_async; do
    wrap+=("-Wl,--wrap=xpu_$name")
done
compile_gate() {
    "${cc[@]}" -DK2RT_COPY_ONLY=1 -DK2RT_FIXED_PD=1 "$1/gate.c" backends/kl1/xre.c "$out/trace.c" \
        "${wrap[@]}" -L"$rel" -lk2rt -L"$vendor/xre" -l:libxpurt.so.1 -l:libcrypto.so.3 -lm -pthread \
        -Wl,-rpath,'$ORIGIN' -Wl,-z,defs -o "$2/k2rt-gate"
}
compile_gate "$out" "$rel"
sha256sum "$rel"/* "$src"/{gate.patch,build.sh,verify_layer.py,mock_test.py} "$out"/{gate.c,pins.h} "$ref"/{gate.c,mock_fixture.py} include/k2rt{,_buffer,_dispatch}.h backends/kl1/{internal.h,xre.c} \
    tools/kl1/trace.c "$out/trace.c" "$base"/emulate.cpp "$prior"/{mock.c,emulate.cpp} compiler/packed/transport.xpu tensor/packed/project.xpu > "$out/hashes.txt"
bin="$rel/k2rt-gate"
readelf -d "$bin" | grep -E 'NEEDED|RUNPATH'
nm -D --undefined-only "$bin" | awk '$2~/^xpu_/{print $2}' | LC_ALL=C sort > "$out/xre-imports.txt"
printf '%s\n' xpu_create_cl_func xpu_current_device xpu_device_get_attr xpu_free xpu_launch_argument_set \
    xpu_launch_async xpu_launch_config xpu_malloc xpu_memcpy xpu_set_device xpu_stream_create \
    xpu_stream_destroy xpu_wait | diff -u - "$out/xre-imports.txt"
LD_LIBRARY_PATH="$vendor/xre" ldd -r "$bin" | tee "$out/release.ldd"
grep -F "libxpurt.so.1 => $vendor/xre/libxpurt.so.1 " "$out/release.ldd"
grep -F "libk2rt.so => $rel/libk2rt.so " "$out/release.ldd"
sed -e 's/launched<6/launched<544/' -e 's/launched==6/launched==544/g' "$prior/mock.c" > "$mock/mock.c"
mkdir -p "$mock/xpu/kernel"
: > "$mock/xpu/kernel/cluster_header.h"
g++ -std=c++11 -fPIC -O2 -ffp-contract=off -DK2RT_HOST_TRANSPORT=1 -DPACKED_BITS=1 \
    -c tensor/packed/host/emulate.cpp -o "$mock/ptq.o"
g++ -std=c++11 -fPIC -O2 -ffp-contract=off -I"$mock" -c "$prior/emulate.cpp" -o "$mock/llvm.o"
clang -fPIC -O2 -Wno-override-module -ffp-contract=off -c "$gate/arithmetic.ll" -o "$mock/arithmetic.o"
"${cc[@]}" -shared -fPIC "$mock/mock.c" "$mock"/{ptq,llvm,arithmetic}.o -Wl,-z,defs \
    -Wl,-soname,libxpurt.so.1 -o "$mock/libxpurt.so.1"
cp "$out/gate.c" "$rel"/{ptq.bin,llvm.bin,x.bin} "$mock/"
# The sparse file is private temporary mock data. Only the first tile is a real slice.
tmp=$(mktemp -d)
trap 'rm -f "$tmp/model.gguf"; rmdir "$tmp"' EXIT
python3 -B "$ref/mock_fixture.py" "$runtime/bonsai.ptq" "$tmp/model.gguf" "$mock"
compile_gate "$mock" "$mock"
export LD_LIBRARY_PATH="$mock:$rel"
ldd -r "$mock/k2rt-gate" | tee "$out/mock.ldd"
grep -F "libxpurt.so.1 => $mock/libxpurt.so.1 " "$out/mock.ldd"
python3 -B "$src/mock_test.py" "$mock" "$tmp/model.gguf" "$bin"
