#!/usr/bin/env bash
# Optional offline bootstrap for Linux builders without Rust. Source this file.
set -euo pipefail
rust_home=$(mktemp -d)
target=x86_64-unknown-linux-gnu
for package in rustc rust-std cargo; do
    archive="$package-1.85.1-$target.tar.xz"
    cache="${RUST_CACHE:?}"
    component=$package
    if [ "$package" = cargo ]; then cache="${CARGO_CACHE:?}"; fi
    if [ "$package" = rust-std ]; then component="rust-std-$target"; fi
    (cd "$cache" && sha256sum --check "$archive.sha256")
    tar -xJf "$cache/$archive" --strip-components=2 -C "$rust_home" "${archive%.tar.xz}/$component"
done
export PATH="$rust_home/bin:$PATH" CARGO_HOME="$rust_home/cargo"
