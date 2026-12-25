#!/bin/sh
# Run from the package root. No SDK, network, Cargo or external crates.
set -eu
out=${1:-"$(mktemp -d)"}
mkdir -p "$out"
rustc -vV
cc --version | head -1
rustc --edition=2021 -D warnings --cfg 'feature="dispatch"' --test runtime/lib.rs -o "$out/runtime-tests"
"$out/runtime-tests"
rustc --edition=2021 -D warnings --cfg 'feature="dispatch"' -O --crate-type=cdylib --crate-name=k2rt runtime/lib.rs -o "$out/libk2rt.so"
cc -std=c11 -Wall -Wextra -Werror -Iinclude runtime/caller.c -L"$out" -Wl,-rpath,'$ORIGIN' -lk2rt -o "$out/caller"
"$out/caller"
cc -std=c11 -Wall -Wextra -Werror -Iinclude runtime/buffer_caller.c -L"$out" -Wl,-rpath,'$ORIGIN' -lk2rt -o "$out/buffer-caller"
"$out/buffer-caller"
cc -std=c11 -Wall -Wextra -Werror -Iinclude runtime/queue_caller.c -L"$out" -Wl,-rpath,'$ORIGIN' -lk2rt -o "$out/queue-caller"
"$out/queue-caller"
cc -std=c11 -Wall -Wextra -Werror -Iinclude runtime/card_caller.c -L"$out" -Wl,-rpath,'$ORIGIN' -lk2rt -o "$out/card-caller"
"$out/card-caller"
cc -std=c11 -Wall -Wextra -Werror -Iinclude runtime/core_caller.c -L"$out" -Wl,-rpath,'$ORIGIN' -lk2rt -o "$out/core-caller"
"$out/core-caller"
mkdir -p "$out/minimal"
rustc --edition=2021 -D warnings --crate-type=cdylib --crate-name=k2rt runtime/lib.rs -o "$out/minimal/libk2rt.so"
cc -std=c11 -Wall -Wextra -Werror -DWITHOUT_DISPATCH -Iinclude runtime/core_caller.c -L"$out/minimal" -Wl,-rpath,'$ORIGIN' -lk2rt -o "$out/minimal/core-caller"
"$out/minimal/core-caller"
sha256sum "$out/libk2rt.so" runtime/*.rs runtime/card/*.rs runtime/*.c include/k2rt*.h
