#!/usr/bin/env bash
# Host only. Link the real Rust runtime, never load or execute SDK objects.
set -euo pipefail
core=$(realpath "$1")
dir=$(mktemp -d)
cp "$core" "$dir/libk2rt.so"
flags=(-std=c++17 -Wall -Wextra -Werror -Iinclude -O3 -ffp-contract=off -pthread)
libs=(-L"$dir" -lk2rt -Wl,-rpath,'$ORIGIN',-z,now,-z,defs)
g++ "${flags[@]}" -fPIC -shared backends/logical/card.cpp backends/logical_batch/card.cpp "${libs[@]}" -ldl -o "$dir/libk2rt_card.so"
g++ "${flags[@]}" -DK2RT_TEST_WORKER -Iruntime/pool_compute/mock -include runtime/admission/pause.h \
    -DK2RT_POOL_PHYSICAL_RANK backends/logical/worker.cpp runtime/pool_compute/kl1.cpp "${libs[@]}" -o "$dir/k2rt-card-worker"
g++ "${flags[@]}" -DK2RT_MOCK_REDUCE -Itensor/card_reduce/mock \
    tensor/card_reduce/{card,worker}.cpp runtime/admission/test.cpp \
    "${libs[@]}" -lk2rt_card -l:libcrypto.so.3 -o "$dir/test"
sha256sum runtime/admission/*.{h,cpp,sh} backends/logical/{card.cpp,worker.cpp,owner_session.hpp,wire.h} \
    backends/kl1/xre_rank.h runtime/pool_compute/kl1.cpp runtime/pool_compute/mock/xpu/*.h \
    tensor/card_reduce/{card.cpp,worker.cpp,private.h} "$dir/"*
cd "$dir"
timeout 60 stdbuf -oL ./test
