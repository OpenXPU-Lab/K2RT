#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$(realpath "$1")/build
image=$(realpath "$2")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cc -std=c11 -Wall -Wextra -Werror -O2 -pthread "$here/test_hal.c" \
  "$build/libfleet_hal.a" "$build/libiree.a" -ldl -lm -o "$tmp/test_hal"
"$tmp/test_hal" "$image"
