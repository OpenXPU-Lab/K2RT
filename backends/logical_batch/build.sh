#!/usr/bin/env bash
# Build an ordinary unified runtime and the offline regression fixtures.
set -euo pipefail
out=$(realpath -m "$1")
sdk=$(realpath "$2")
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$(mktemp -d)}"
cargo test --offline --locked --release --lib
bash runtime/admission/build.sh "$out" "$sdk"
bash backends/logical_batch/test.sh "$out/fc" 2>&1 | tee "$out/batch-test.log"
bash runtime/admission/test.sh "$out/fc/bin/libk2rt.so" 2>&1 | tee "$out/host.log"
bash runtime/admission/contest.sh "$out" "$out/contest" "$sdk"
cmp "$out/fc/bin/libk2rt.so" "$out/contest/bin/libk2rt.so"
cmp "$out/fc/bin/libk2rt_card.so" "$out/contest/bin/libk2rt_card.so"
cmp "$out/fc/bin/k2rt-card-worker" "$out/contest/bin/k2rt-card-worker"
echo "PASS shared runtime and admission"
