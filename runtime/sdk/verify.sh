#!/usr/bin/env bash
# Linux x86-64 host regression. Invoke with an immutable pre-exchange checkout
# and an output directory, with Rust 1.85+ and a C compiler on PATH.
set -euo pipefail
src=$(cd "$(dirname "$0")/../.." && pwd)
baseline=$(cd "${1:?baseline source directory}" && pwd)
out=$(cd "${2:?output directory}" && pwd)
build=$(mktemp -d)
export CARGO_INCREMENTAL=0

cd "$src"
rustc --version
cargo --version
cc --version | head -n 1
export CARGO_TARGET_DIR="$build/current"
cargo test --release --locked --offline --no-default-features
cargo test --release --locked --offline --all-features
cargo build --release --locked --offline
current="$CARGO_TARGET_DIR/release"
export CARGO_TARGET_DIR="$build/legacy"
cargo build --manifest-path "$baseline/Cargo.toml" --release --locked --offline
legacy="$CARGO_TARGET_DIR/release"

cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -shared -I"$src/include" \
    runtime/sdk/mock.c -o "$build/libk2rt_sdk_mock.so"
cc -std=c11 -Wall -Wextra -Werror -O2 -pthread -I"$src/include" \
    runtime/sdk/exchange_client.c -L"$build" -lk2rt_sdk_mock -L"$current" -lk2rt \
    -o "$build/exchange_client"
cc -std=c11 -Wall -Wextra -Werror -O2 -I"$baseline/include" \
    runtime/sdk/legacy_client.c runtime/sdk/mock.c -L"$legacy" -lk2rt \
    -o "$build/legacy_client"

LD_LIBRARY_PATH="$legacy" "$build/legacy_client"
LD_LIBRARY_PATH="$current" "$build/legacy_client"
LD_LIBRARY_PATH="$current:$build" "$build/exchange_client"
nm -D --defined-only "$legacy/libk2rt.so" | awk '$3 ~ /^k2rt_/ {print $3}' | sort > "$build/abi-before.txt"
nm -D --defined-only "$current/libk2rt.so" | awk '$3 ~ /^k2rt_/ {print $3}' | sort > "$build/abi-after.txt"
comm -23 "$build/abi-before.txt" "$build/abi-after.txt" > "$build/abi-removed.txt"
comm -13 "$build/abi-before.txt" "$build/abi-after.txt" > "$build/abi-added.txt"
test ! -s "$build/abi-removed.txt"
grep -Fx 'k2rt_exchange_get_api' "$build/abi-added.txt"
readelf -d "$current/libk2rt.so" "$build/libk2rt_sdk_mock.so" > "$build/dynamic.txt"
awk '/NEEDED/ && $0 !~ /\[(libc[.]so[.]6|libgcc_s[.]so[.]1|ld-linux-x86-64[.]so[.]2)\]/ {exit 1}' "$build/dynamic.txt"
cp "$current/libk2rt.so" "$build/"{libk2rt_sdk_mock.so,legacy_client,exchange_client,abi-before.txt,abi-after.txt,abi-removed.txt,abi-added.txt,dynamic.txt} "$out/"
cd "$out"
sha256sum libk2rt.so libk2rt_sdk_mock.so legacy_client exchange_client > SHA256SUMS
cat SHA256SUMS
