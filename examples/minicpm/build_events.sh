#!/bin/bash
set -euo pipefail
out=$(realpath -m "$1")
mkdir -p "$out"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared -pthread -DK2RT_EVENTS_ONLY)
for arm in control k2rt; do
    if [ "$arm" = k2rt ];then flags+=(-DK2RT_CAPTURE_NO_TIMING);fi
    file="$out/libk2rt-events-$arm.so"
    g++ "${flags[@]}" examples/minicpm/capture.cpp -l:libcrypto.so.3 -ldl -Wl,-z,defs -o "$file"
    ldd -r "$file" | tee "$file.ldd"
    if grep -Eq 'not found|undefined symbol' "$file.ldd";then exit 1;fi
done
sha256sum "$out/"*.so examples/minicpm/{capture.cpp,locked_batch.py,audit_capture.py,fixed_batch.py} | tee "$out/events.sha256"
