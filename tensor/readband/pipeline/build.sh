#!/usr/bin/env bash
# Offline only. Build the host and KL1 images, but execute the host mock only.
set -euo pipefail
cd /src
output=$(cd "${2:?writable output directory}" && pwd)
here=tensor/readband/pipeline
source tools/kl1/build_kernel.sh
init_kl1 "${1:?frozen toolchain archive}"
python3 -B "$here/audit_xtdk.py" "$xtdk/lib/clang/10.0.1/include/xpu/kernel/cluster_memory.h" \
    | tee "$output/xtdk-contract.json"
for slots in 1 2; do
    build_kl1 "k2rt_hbm_gemv_s${slots}" "$here/gemv.xpu" "$output/gemv-s${slots}" "-DSLOTS=$slots"
done
build_kl1 k2rt_hbm_gemv_split "$here/gemv.xpu" "$output/gemv-split" -DSLOTS=2 -DSPLIT=1
c++ -std=c++17 -O2 -Wall -Wextra -Werror "$here/host.cpp" -o "$build_root/host"
"$build_root/host" "$output" | tee "$output/host.json"
cp "$build_root/host" "$output/host"
python3 -B "$here/review.py" "$output" | tee "$output/static-review.json"
