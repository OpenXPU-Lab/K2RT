#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 1 ]] || { echo 'usage: test.sh MAIN45_GRAPH_BUILD_ROOT' >&2; exit 2; }
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$1")
libs="$root/build/bin"
src="$root/source"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
(cd "$src" && sha256sum -c "$here/after.sha256" && sha256sum -c "$here/hc-after.sha256")
export LD_LIBRARY_PATH="$libs"
g++-11 -shared -fPIC -O2 "$here/mock-head.cpp" -o "$tmp/head.so"
g++-11 -std=c++17 -O2 -I"$src/src" -I"$src/ggml/include" "$here/test-head.cpp" \
    -L"$libs" -l:libggml-base.so.1 -l:libggml-cpu.so.1 -ldl -o "$tmp/test-head"
export K2RT41_LAYERS=7 K2RT41_CONFIG="$tmp/model" K2RT41_LIB="$tmp/head.so"
"$tmp/test-head" 2> "$tmp/positive.log"
grep -q 'K2RT44 event=head status=0' "$tmp/positive.log"
grep -q 'K2RT41 event=summary attempted=1 completed=1 failed=0' "$tmp/positive.log"
must_abort() {
    local label=$1 message=$2 status=0
    shift 2
    "$@" 2> "$tmp/$label.log" || status=$?
    test "$status" = 134
    grep -q "$message" "$tmp/$label.log"
}
must_abort shape 'invalid Q6 head tensor layout' "$tmp/test-head" shape
must_abort session 'requires the active K2RT41 session' "$tmp/test-head" session
must_abort fail 'provider rejected Q6 head' env MOCK_HEAD_MODE=fail "$tmp/test-head"
must_abort partial 'did not produce all finite logits' env MOCK_HEAD_MODE=partial "$tmp/test-head"
for label in positive shape fail partial; do
    grep -q 'MOCK_HEAD_RETIRED' "$tmp/$label.log"
done
echo '248320 logits complete, four negative controls and session retirement passed'
