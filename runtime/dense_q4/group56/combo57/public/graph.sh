#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
pp=$(realpath -e "$1")
shift
# Reproduce the qualified assertion strings, without creating the original
# temporary directory. Source files, ABI and compiler optimization are unchanged.
t=$(mktemp -d)
export CMAKE_TOOLCHAIN_FILE="$t/diagnostics.cmake"
cat > "$CMAKE_TOOLCHAIN_FILE" <<'EOF'
set(CMAKE_CXX_FLAGS_INIT "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=/tmp/tmp.cTRh6FIuKP/llama")
EOF
bash "$pp/build.sh" "$@"
