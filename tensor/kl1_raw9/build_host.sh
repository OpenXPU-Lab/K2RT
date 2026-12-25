#!/usr/bin/env bash
set -euo pipefail
build=$(mktemp -d)
trap 'rm -r -- "$build"' EXIT
echo 'ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a  /pkg/sdk.tgz' | sha256sum -c -
sdk="${K2RT_SDK_ARCHIVE_PREFIX:?set K2RT_SDK_ARCHIVE_PREFIX}"/xre
tar -xzf /pkg/sdk.tgz -C "$build" "$sdk/include" "$sdk/so"
xre="$build/$sdk"
echo "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $xre/so/libxpurt.so" | sha256sum -c -
if [[ ! -e "$xre/so/libxpurt.so.1" ]]; then
    ln -s libxpurt.so "$xre/so/libxpurt.so.1"
fi
for arm in a b; do
    /usr/bin/c++ -std=c++17 -O2 -Wall -Wextra -Werror -isystem "$xre/include" \
      /src/tensor/kl1_raw9/host.cpp "$xre/so/libxpurt.so" -Wl,-rpath,"$xre/so" -o "$build/raw9-host-$arm" \
      > "/out/host-build-$arm.log" 2>&1
done
cmp "$build/raw9-host-a" "$build/raw9-host-b"
ldd -r "$build/raw9-host-a" > /out/host-linkage.txt
if grep -E 'not found|undefined symbol' /out/host-linkage.txt; then exit 1; fi
status=0
"$build/raw9-host-a" 0 missing.img missing.a missing.w missing.y 4 16 32 2 4 17 0 1 > /out/host-negative.log 2>&1 || status=$?
test "$status" = 1
grep -F 'invalid raw9 geometry' /out/host-negative.log
sha256sum "$build/raw9-host-a" "$build/raw9-host-b" > /out/host-sha256.txt
