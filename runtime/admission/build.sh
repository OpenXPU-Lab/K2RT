#!/usr/bin/env bash
# Linux x86_64. Offline only. Use a fresh output directory, with cargo on PATH.
set -euo pipefail
out=$(realpath -m "$1")
sdk=$(realpath "$2")
mkdir "$out"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$out/target}"
bash backends/logical/build.sh "$out/fc" "$sdk" 2>&1 | tee "$out/fc-build.log"
bash backends/logical/fork_test.sh "$out/fc" 2>&1 | tee "$out/fork.log"
core="$out/fc/bin/libk2rt.so"
bash tensor/card_reduce/build.sh "$out/cap" "$sdk" "$core" 2>&1 | tee "$out/cap-build.log"
bash tensor/card_reduce/test.sh "$out/cap/mock" "$core" 2>&1 | tee "$out/cap-cpu.log"
sha256sum "$out/"{fc,cap}/bin/* runtime/admission/{build.sh,gate.h} | tee "$out/production.sha256"
