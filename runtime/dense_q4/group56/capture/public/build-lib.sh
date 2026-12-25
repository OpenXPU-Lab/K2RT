#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
lib=$(realpath -e "$1")
fixed=$(realpath -e "$2")
prior=$(realpath -e "$3")
evo=$(realpath -e "$4")
out=$(realpath -e "$5")
export LD_LIBRARY_PATH="$XTDK_DIR/shlib:$XTDK_DIR/lib"
export LC_ALL=C
echo "122a72a53d0f86dd057c1508456e68d8e2a83237793f5f7c1e102829062b3db0  $prior/hpc54-auto.patch" | sha256sum -c -
echo "e6904473a53d277df1418351da1363d99c61981d141d6ff72c8b1d90233d6eb7  $prior/fixed.sha256" | sha256sum -c -
python3 -IB "$prior/check.py" fixed "$fixed"
for arm in a b;do
    x=$(mktemp -d)
    cd "$x"
    cp -a "$lib" work
    cd work
    sed -i 's/\r$//' src/q4-common.inc
    git apply "$prior/hpc54-auto.patch"
    git apply "$evo/evo55.patch"
    cp "$evo/evo55.inc" src/
    sha256sum -c "$evo/after.sha256"
    python3 -IB "$d/provider.py"
    cmake -S . -B "$x/b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$x=/build" -DCMAKE_INSTALL_PREFIX="$x/kit" -DKUNLUN_BUILD_BENCHMARKS=OFF -DKUNLUN_PREBUILT_KERNELS="$fixed"
    cmake --build "$x/b" -j2 --target kunlunk200
    cmake --install "$x/b" > "$x/install.txt"
    diff -qr "$fixed" "$x/kit/lib/kunlunk200/kernels"
    mkdir "$out/$arm"
    cp -L "$x/kit/lib/libkunlunk200.so" "$out/$arm/"
    cp "$x/kit/include/kunlun/k200.h" "$out/$arm/"
done
cd "$out"
cmp a/libkunlunk200.so b/libkunlunk200.so
cmp a/k200.h b/k200.h
sha256sum {a,b}/{libkunlunk200.so,k200.h}
