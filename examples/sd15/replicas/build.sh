#!/usr/bin/env bash
# From the source root: bash examples/sd15/replicas/build.sh SDK INSTALL ARCHIVES NEW
set -euo pipefail
sdk=$(realpath "$1")
install=$(realpath "$2")
archives=$(realpath "$3")
out=$(realpath -m "$4")
mkdir "$out"
app=$out/release
tree=$out/tree
here=examples/sd15/replicas
mkdir "$app"
python3 -B "$here/vendor.py" "$archives" "$tree" > "$out/vendor.sha256"
(cd "$install" && sha256sum -c --strict SHA256SUMS > "$out/install.log")
cp "$install/"{libk2rt.so,libk2rt_native_arena.so,libk2rt_pointwise.so} "$app/"
cp "$here/run.py" "$tree/unet/"{pipeline.py,prepare.py,tokenizer.json} "$app/"
cp runtime/scheduler/process_queue.py "$app/"
flags=(-O2 -std=c++17 -mf16c -ffp-contract=off -Iinclude -I"$tree" -I"$here" -Iexamples/sd15 -isystem "$sdk/xtcl/include")
ldflags=(-L"$app" -lk2rt_native_arena -L"$sdk/xtcl/so" -lxpuapi -L"$sdk/xre" -l:libxpurt.so.1 -ldl
         -Wl,-rpath,'$ORIGIN',-z,now,-z,defs -Wl,-rpath-link,"$app")
g++ "${flags[@]}" -DK2RT_SD_SCRATCH_BYTES=805306368 "$tree/unet/trajectory.cpp" "${ldflags[@]}" -lk2rt_pointwise -o "$app/k2rt-sd-unet"
g++ "${flags[@]}" "$tree/vae/vae.cpp" "${ldflags[@]}" -o "$app/k2rt-sd-vae"
export LD_LIBRARY_PATH="$app:$sdk/xtcl/so:$sdk/xre"
for name in k2rt-sd-{unet,vae}; do
    ldd -r "$app/$name" > "$out/$name.ldd"
    if grep -Eq 'undefined symbol|not found' "$out/$name.ldd"; then exit 1; fi
    for lib in libk2rt.so libk2rt_native_arena.so; do
        grep -F "$lib => $app/$lib " "$out/$name.ldd"
    done
    nm -DuC "$app/$name" > "$out/$name.imports"
    if grep -E 'xpu_(create_sd_func|launch|load_module)' "$out/$name.imports"; then exit 1; fi
    grep -E 'xpu_(set_device|current_device)' "$out/$name.imports"
done
grep -F "libk2rt_pointwise.so => $app/libk2rt_pointwise.so " "$out/k2rt-sd-unet.ldd"
g++ -std=c++17 -O2 -Iinclude -pthread runtime/native_arena/test.cpp -L"$app" -lk2rt_native_arena -o "$out/arena-check"
"$out/arena-check"
(cd "$app" && sha256sum * > SHA256SUMS && sha256sum -c --strict SHA256SUMS)
