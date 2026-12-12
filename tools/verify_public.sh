#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

work=$(mktemp -d "${TMPDIR:-/tmp}/k2rt-public.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export CARGO_NET_OFFLINE=true CARGO_TARGET_DIR="$work/cargo" LC_ALL=C
unset LD_PRELOAD LD_LIBRARY_PATH

rustc --version
cargo test --locked --offline
cargo test --locked --offline --all-features
cargo build --release --locked --offline

library="$CARGO_TARGET_DIR/release"
test -f "$library/libk2rt.so"
for name in caller buffer_caller queue_caller card_caller; do
    "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -Iinclude "runtime/$name.c" \
        -L"$library" -Xlinker -rpath -Xlinker "$library" -lk2rt -o "$work/$name"
    "$work/$name"
done
python3 -IB tools/reproduce_device.py --self-test
printf '%s\n' 'PASS K2RT host tests and dynamically linked public C ABI'
