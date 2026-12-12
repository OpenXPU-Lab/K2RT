#!/bin/bash
# Offline build in Linux. The mock shares the same code and uses distinct fixture hashes.
set -euo pipefail
umask 077
vendor=$(realpath "$1")
runtime=$(realpath "$2")
out=$(realpath "$3")
cd "$(dirname "$0")/../.."
src=examples/bonsai
base=tensor/packed/host
rel="$out/release"
mock="$out/mock"
mkdir "$rel" "$mock"
echo "a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5  $vendor/xtcl/include/xpu/runtime.h
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $vendor/xre/libxpurt.so.1
4e6751ac40125e882c67f70b4e878709f3fea52c31ccdd8ba8e96cefdaa18288  $runtime/libk2rt.so
560e5579b031543c46aa57d4462a9a17a7170c6202b58434b24b499f524439f6  tensor/packed/project.xpu
809d3e592402518d6be21876b86106d41e3e31007598b926cf7d5b3c636dba99  $base/mock.c
e5fc6d8b28d2206d187e7a9044aaf1aeb79c50e718966736c911fa0ed81b37ef  tools/kl1/trace.c
be567cd5b1a6352d6f7269ff0bc1d45f5d0396fd6ef9a932d9ffa01afc5af844  $runtime/ptq.bin
8462e4d9f8e7ce213469a25767868e14974daab6cd88e7d776ead10f820edd37  $runtime/x.bin
f5625703470a1e217ca7786c6ef752d7828e1e589b2b17dd40e2b10bdac0fcd4  $runtime/bonsai.ptq" | sha256sum -c -
cp "$runtime"/{libk2rt.so,ptq.bin,x.bin} "$rel/"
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
compile_gate "$src" "$rel"
sha256sum "$rel"/* "$src"/{gate.c,pins.h,build.sh} include/k2rt{,_buffer,_dispatch}.h backends/kl1/{internal.h,xre.c} \
    tools/kl1/trace.c "$out/trace.c" "$base"/{mock.c,emulate.cpp} tensor/packed/project.xpu > "$out/hashes.txt"
bin="$rel/k2rt-gate"
readelf -d "$bin" | grep -E 'NEEDED|RUNPATH'
nm -D --undefined-only "$bin" | awk '$2~/^xpu_/{print $2}' | LC_ALL=C sort > "$out/xre-imports.txt"
printf '%s\n' xpu_create_cl_func xpu_current_device xpu_device_get_attr xpu_free xpu_launch_argument_set \
    xpu_launch_async xpu_launch_config xpu_malloc xpu_memcpy xpu_set_device xpu_stream_create \
    xpu_stream_destroy xpu_wait | diff -u - "$out/xre-imports.txt"
LD_LIBRARY_PATH="$vendor/xre" ldd -r "$bin" | tee "$out/release.ldd"
grep -F "libxpurt.so.1 => $vendor/xre/libxpurt.so.1 " "$out/release.ldd"
grep -F "libk2rt.so => $rel/libk2rt.so " "$out/release.ldd"
for b in 1 4; do
    g++ -std=c++11 -fPIC -O2 -ffp-contract=off -DK2RT_HOST_TRANSPORT=1 -DPACKED_BITS=$b \
        -c "$base/emulate.cpp" -o "$mock/$b.o"
done
sed -e 's/next==3 \&\& !launched/next==3 \&\& !pending/' \
    -e 's/pending=launched=1;/pending=1; next=0; ++launched; if (bad("stale") \&\& launched==2) return 0;/' \
    "$base/mock.c" > "$mock/mock.c"
"${cc[@]}" -shared -fPIC "$mock/mock.c" "$mock"/{1,4}.o -Wl,-z,defs \
    -Wl,-soname,libxpurt.so.1 -o "$mock/libxpurt.so.1"
cp "$src/gate.c" "$rel"/{ptq.bin,x.bin} "$mock/"
# The sparse file is private temporary mock data. Only the first tile is a real slice.
tmp=$(mktemp -d)
trap 'rm -f "$tmp/model.gguf"; rmdir "$tmp"' EXIT
python3 -B "$src/mock_fixture.py" "$runtime/bonsai.ptq" "$tmp/model.gguf" "$mock"
compile_gate "$mock" "$mock"
export LD_LIBRARY_PATH="$mock:$rel"
ldd -r "$mock/k2rt-gate" | tee "$out/mock.ldd"
grep -F "libxpurt.so.1 => $mock/libxpurt.so.1 " "$out/mock.ldd"
python3 -B "$src/mock_test.py" "$mock" "$tmp/model.gguf" "$bin"
