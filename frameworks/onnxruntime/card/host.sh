#!/bin/bash
# Host verification using the generated mock directory only.
set -euo pipefail
out=$(realpath "$1")
here=$PWD/frameworks/onnxruntime/card
pool=$PWD/frameworks/onnxruntime/pooled
export PYTHONPATH="$out/release:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset LD_LIBRARY_PATH K2RT_ORT_CONCURRENCY K2RT_ORT_GUARD K2RT_ORT_FC_BYTES K2RT_MOCK_FAIL
grep -aq K2RT_MOCK_FAIL "$out/mock/k2rt-card-worker"
ldd -r "$out/mock/plugin.so" | grep -F "libk2rt_card.so => $out/mock/libk2rt_card.so "
python3 -Bs "$pool/test_convert.py"
python3 -Bs "$here/test_card.py" "$out"
python3 -Bs "$here/test_shapes.py" "$out"
g++ -O2 -std=c++17 -pthread -Wall -Wextra -Werror -Iinclude "$here/test_lazy.cpp" -o "$out/mock/test_lazy"
timeout 30 "$out/mock/test_lazy"
for profile in auto quota shared replicas fixed background eager; do
    script=check.py
    verify=verify.py
    if [[ "$profile" != auto && "$profile" != quota ]]; then
        script=parallel.py
        verify=verify_parallel.py
    fi
    stages=(audit single run)
    if [[ "$profile" == fixed || "$profile" == background || "$profile" == eager ]]; then stages+=(burst); fi
    for stage in "${stages[@]}"; do
        dir="$out/host-$profile-$stage"
        if [[ ! -f "$dir/receipt.json" ]]; then
            mkdir "$dir"
            (cd "$dir"; python3 -Bs "$out/release/$script" "$out/release" "$out/mock/plugin.so" "$profile" "$stage")
        fi
        python3 -B -S "$here/$verify" "$dir" "$profile" "$stage"
    done
done
