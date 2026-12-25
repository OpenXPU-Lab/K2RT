#!/bin/bash
# Input is a read-only, privately provisioned K200 hardware archive.
# No vendor source, toolchain component or built device image is redistributed.
set -euo pipefail
archive=$(realpath "$1")
out=$(realpath "$2")
src="$archive/originals/sd15-kernel-build/community"
package="$archive/private-dependencies/k200-6edbd724-source-build-v3-20261117.tar.gz"
printf '%s  %s\n' ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a "$package" | sha256sum -c -
cd "$src"
sha256sum -c - <<'EOF'
2d2ff8774905b5d2869d1b5b931c7203593c1a021f83b0a7e737e38ef9955031  cdnn_mac_int16_pipe2.xpu
f541ab15db9521e93768434f4406e0d846b57e79a114bd8d7bbde780fb7737be  cdnn_ref.h
e4d1a6ed886fcd7b95b107af805d420c8302cf25d4b3f090e8e72f0bd1759b01  compile-xpu.sh
5a6188205516b7179a3b8b869acaa22de1d6084f35b2cccade4225acd860966e  LICENSE
EOF
scratch=$(mktemp -d)
cd "$scratch"
tar -xzf "$package" source-package-v3/toolchain/xtdk source-package-v3/toolchain/emulation
tools=$PWD/source-package-v3/toolchain
export XTDK_DIR=$tools/xtdk
export AARCH64_SYSROOT=$tools/emulation/usr/aarch64-linux-gnu
export QEMU_AARCH64=$tools/emulation/usr/bin/qemu-aarch64-static
stem=cdnn_mac_int16_pipe2
for name in a b; do
    bash "$src/compile-xpu.sh" "$src/$stem.xpu" "$PWD/$name"
done
cmp "a/$stem.bin" "b/$stem.bin"
cmp "a/$stem.entry" "b/$stem.entry"
sha256sum "a/$stem.bin" "a/$stem.entry"
wc -c "a/$stem.bin"
cp "a/$stem.bin" "a/$stem.entry" "$out/"
