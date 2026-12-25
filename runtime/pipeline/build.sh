#!/usr/bin/env bash
# Run in the K2RT root with no physical devices or network.
set -euo pipefail
out=$(realpath -m "$1")
sdk=$(realpath "$2")
rust=$(realpath "$3")
p=runtime/pipeline
mkdir -p "$out/bin" "$out/mock"
cp "$rust" "$out/bin/libk2rt.so"
inputs=("$rust" "$sdk/xre/libxpurt.so.1" "$sdk/xtcl/so/libxpuapi.so"
        "$sdk/xtcl/include/xpu/"{runtime.h,xdnn.h,refactor/math.h,refactor/context/newcontext.h}
        include/{k2rt,k2rt_buffer,k2rt_card_plan,k2rt_card_reduce}.h runtime/admission/gate.h
        tensor/card_reduce/{internal/owner.h,internal/children.h,private.h}
        "$p/"{pipeline.h,pipeline.cpp,coordinator.inc,host.h,host.inc,cli.cpp,build.sh})
sha256sum "${inputs[@]}" > "$out/sources.log"
build_id=$(cut -d' ' -f1 "$out/sources.log" | sha256sum | cut -d' ' -f1)
echo "$build_id" > "$out/build-id"
flags=(-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -fvisibility=hidden
       -ffunction-sections -fdata-sections -Wl,--gc-sections -Iinclude)
device=(-isystem "$sdk/xtcl/include" -L"$sdk/xre" -l:libxpurt.so.1 -L"$sdk/xtcl/so" -lxpuapi)
libs=(-L"$out/bin" -lk2rt -l:libcrypto.so.3 -Wl,-rpath,'$ORIGIN' -Wl,-z,defs)
g++ "${flags[@]}" -isystem "$sdk/xtcl/include" -DBUILD_ID="\"$build_id\"" -fPIC -c "$p/pipeline.cpp" -o "$out/pipeline.o"
g++ "${flags[@]}" "$out/pipeline.o" "$p/cli.cpp" "${libs[@]}" "${device[@]}" -o "$out/bin/k2rt-pipeline"
g++ "${flags[@]}" -shared "$out/pipeline.o" "${libs[@]}" "${device[@]}" -o "$out/bin/libk2rt_stage.so"
export LD_LIBRARY_PATH="$out/bin:$sdk/xre:$sdk/xtcl/so"
ldd -r "$out/bin/k2rt-pipeline" "$out/bin/libk2rt_stage.so" | tee "$out/dependencies.log"
if grep -Eq 'not found|undefined symbol' "$out/dependencies.log"; then exit 1; fi
sha256sum "$out/bin/"* | tee "$out/hashes.log"
g++ "${flags[@]}" -DK2RT_MOCK_REDUCE -DBUILD_ID="\"mock-$build_id\"" -Itensor/card_reduce/mock \
    -c "$p/pipeline.cpp" -o "$out/mock/pipeline.o"
g++ "${flags[@]}" "$out/mock/pipeline.o" "$p/cli.cpp" "${libs[@]}" -o "$out/mock/cli"
