#!/usr/bin/env bash
# Mount this directory at /src and provide a read-only toolchain archive.
set -euo pipefail
pkg="${K2RT_XTDK_ARCHIVE:?set K2RT_XTDK_ARCHIVE to the mounted archive}"
printf '%s  %s\n' ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a "$pkg" | sha256sum -c -
mkdir -p /tmp/kl1/stubs/gnu
cd /tmp/kl1
touch stubs/gnu/stubs-x32.h
tar -xzf "$pkg" source-package-v3/toolchain/xtdk source-package-v3/toolchain/emulation
sdk="$PWD/source-package-v3/toolchain"
xtdk="$sdk/xtdk"
resource="$xtdk/lib/clang/10.0.1"
export LD_LIBRARY_PATH="$xtdk/shlib:$xtdk/lib"
xt() { "$sdk/emulation/usr/bin/qemu-aarch64-static" -L "$sdk/emulation/usr/aarch64-linux-gnu" "$xtdk/bin/$1" "${@:2}"; }
xt clang-10 --version | sed -E 's#\(ssh://[^ ]+ ([0-9a-f]+)\)#(commit \1)#'
sha256sum "$xtdk/bin/clang-10" "$xtdk/bin/xpu-crt.xpu" "$xtdk/bin/xpu-kernel.t" "$xtdk/bin/lld" "$xtdk/bin/llvm-objcopy"
flags=(-std=c++11 -O2 -fno-builtin -mcpu=xpu --xpu-device-only -resource-dir "$resource" -I"$resource/include" -I"$PWD/stubs" -Wno-duplicate-decl-specifier)
case "${K2RT_ROWS16:-0}" in
    0) name=k2rt_q; source=transport.xpu; lowering=lower.py ;;
    1) name=k2rt_rows16_q; source=rows16.xpu; lowering=rows16.py ;;
    *) echo 'K2RT_ROWS16 must be 0 or 1' >&2; exit 2 ;;
esac
for n in 1 2; do
    entry="$name$n"
    xt clang-10 "${flags[@]}" -DSTAGE="$n" -S -emit-llvm "/src/$source" -o "transport$n.ll"
    python3 "/src/$lowering" "$n" "transport$n.ll" /out
    xt clang-10 "${flags[@]}" -DKERNEL_ENTRY="$entry" -c "$xtdk/bin/xpu-crt.xpu" -o "crt$n.o"
    xt clang-10 -target xpu-baidu-none-gnu -mcpu=xpu -O2 -c -x ir "/out/q$n.target.ll" -o "q$n.o"
    xt llvm-nm --defined-only -g "q$n.o" | tee "/out/q$n.symbols"
    test "$(awk '$2 == "T" {print $3}' "/out/q$n.symbols")" = "$entry"
    xt lld -flavor gnu -gc-sections "crt$n.o" "q$n.o" "$xtdk/lib/linux/libclang_rt.builtins-xpu.a" -T "$xtdk/bin/xpu-kernel.t" -o "/out/q$n.elf"
    python3 /src/extract_image.py "/out/q$n.elf" "/out/q$n.bin"
    xt llvm-objdump -d "q$n.o" > "/out/q$n.asm"
    xt llvm-readelf -h -S "/out/q$n.elf" > "/out/q$n.elf.txt"
    printf '%s\n' "$entry" > "/out/q$n.entry"
done
python3 /src/admit.py /out
sha256sum "/src/$source" "/src/$lowering" /src/{lower.py,admit.py,extract_image.py,build_images.sh} /out/q{1,2}.{ll,target.ll,elf,bin,asm} /out/qimages.h
