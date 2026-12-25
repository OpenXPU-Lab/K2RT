#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
[[ $# == 1 ]] || { echo 'test-host.sh NEW_DIRECTORY' >&2; exit 2; }
mkdir -- "$1"
for test in arena driver generate feedback full wide wide-long measure corpus; do
    flags=()
    source_test=$test
    if [[ $test == wide-long ]]; then
        flags=(-DK2RT_WIDE_LONG -DK2RT_LONG59_V2=1)
        source_test=wide
    fi
    "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -ffp-contract=off -fno-fast-math \
       "-I$root/include" "-I$root/runtime/dense_q4" "-I$root/runtime/kv_cache/kl1" \
       "-I$root/models/native_stack" "${flags[@]}" "$here/tests/test_$source_test.cpp" -o "$1/$test"
    "$1/$test"
done

# Compile the actual CLI dispatch with host-only substitutes for its handlers.
sed -n '/^int main(/,/^} catch(...){return 3;}$/p' "$here/model.cpp" > "$1/cli-main.inc"
for edition in SHORT LONG; do
    "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror "-DK2RT_WIDE_$edition" \
        "-I$1" "$here/tests/test_cli_gate.cpp" -o "$1/cli-gate-$edition"
    "$1/cli-gate-$edition" 2>"$1/cli-gate-$edition.log" || {
        cat "$1/cli-gate-$edition.log" >&2
        exit 1
    }
done
