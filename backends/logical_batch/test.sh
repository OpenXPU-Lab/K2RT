#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
grep -aq K2RT_MOCK_FAIL "$out/mock/k2rt-card-worker"
tests=$(realpath tests/conformance/logical_batch)
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -Iinclude -I. "$tests/negative.cpp" \
    -L"$out/mock" -lk2rt_card -lk2rt -Wl,-rpath,'$ORIGIN',-z,now,-z,defs -o "$out/mock/negative"
gcc -std=c11 -Wall -Wextra -Werror -Iinclude runtime/pool_compute/client.c -L"$out/mock" \
    -lk2rt -Wl,-rpath,'$ORIGIN',-z,now,-z,defs -o "$out/mock/pool-single"
cd "$out/mock"
timeout 20 ./pool-single
timeout 30 ./negative
for args in "audit 32 split_n ab" "single 32 split_n ab" "pair 32 split_n ab" \
            "run 32 pd0 ab" "run 32 pd1 ba" "run 32 auto ab" "run 64 split_n ba" "run 64 split_m ab"; do
    mkdir "$args"
    (cd "$args" && ../k2rt-batch-bench $args >stdout.log)
    grep -x 'PASS logical batch' "$args/stdout.log"
done
python3 -B -S "$tests/test_verify.py" .
