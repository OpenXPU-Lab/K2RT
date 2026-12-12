#!/usr/bin/env bash
set -euo pipefail
echo "ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a  /pkg/sdk.tgz" | sha256sum -c -
cd /tmp
prefix="${K2RT_SDK_ARCHIVE_PREFIX:?set K2RT_SDK_ARCHIVE_PREFIX}"/xre/include
tar -xzf /pkg/sdk.tgz "$prefix"
cd /work/src/tensor/kl1_vector9
flags=(-DVECTOR9_HOST -std=c++17 -O2 -Wall -Wextra -Werror)
modes=(copy fdep fpar xdep xpar mix)
for index in "${!modes[@]}"; do
    mode=${modes[$index]}
    c++ -x c++ "${flags[@]}" -DMODE="$index" -DENTRY="k2rt_vec9_$mode" -c vector.xpu -o "/tmp/$mode.o"
done
# GCC warns about the apostrophe in the skipped device-side #error directive.
c++ -x c++ "${flags[@]}" -Wno-error -DDEFER_FENCE=0 -DENTRY=k2rt_vec9_pseq -c pipeline.xpu -o /tmp/pseq.o
c++ -x c++ "${flags[@]}" -Wno-error -DDEFER_FENCE=1 -DENTRY=k2rt_vec9_pasync -c pipeline.xpu -o /tmp/pasync.o
c++ "${flags[@]}" -isystem "/tmp/$prefix" host.cpp mock.cpp /tmp/*.o -l:libcrypto.so.3 -o /tmp/vector9-mock
python3 -IB /work/machine/vector9_test.py /tmp/vector9-mock
c++ "${flags[@]}" -isystem "/tmp/$prefix" coflow_host.cpp mock.cpp /tmp/*.o -l:libcrypto.so.3 -o /tmp/vector9-coflow-mock
python3 -IB /work/machine/vector9_coflow_test.py /tmp/vector9-coflow-mock
