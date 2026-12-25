#!/usr/bin/env bash
set -euo pipefail
echo "ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a  /pkg/sdk.tgz" | sha256sum -c -
cd /tmp
prefix="${K2RT_SDK_ARCHIVE_PREFIX:?set K2RT_SDK_ARCHIVE_PREFIX}"/xre
tar -xzf /pkg/sdk.tgz "$prefix/include" "$prefix/so/libxpurt.so"
xre="/tmp/$prefix"
echo "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $xre/so/libxpurt.so" | sha256sum -c -
echo "a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5  $xre/include/xpu/runtime.h" | sha256sum -c -
ln -s libxpurt.so "$xre/so/libxpurt.so.1"
for arm in a b; do
    c++ -std=c++17 -O2 -Wall -Wextra -Werror -isystem "$xre/include" /work/src/tensor/kl1_vector9/coflow_host.cpp \
        "$xre/so/libxpurt.so" -l:libcrypto.so.3 -Wl,-rpath,"$xre/so" -o "/tmp/coflow-$arm"
    sha256sum "/tmp/coflow-$arm"
done
cmp /tmp/coflow-a /tmp/coflow-b
ldd -r /tmp/coflow-a | tee /tmp/coflow.ldd
if grep -Eq 'not found|undefined symbol' /tmp/coflow.ldd; then exit 1; fi
status=0
/tmp/coflow-a > /tmp/coflow-negative.log 2>&1 || status=$?
cat /tmp/coflow-negative.log
test "$status" -eq 1
grep -q 'stage=coflow host and absolute batch release' /tmp/coflow-negative.log
