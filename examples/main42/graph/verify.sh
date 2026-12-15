#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
ulimit -c 0
if (( $# != 3 )); then
    printf 'Usage: bash verify.sh LLAMA_CPP_CHECKOUT ENGINE_BIN NEW_REPORT_DIR\n' >&2
    exit 2
fi
package=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
checkout=$(cd "$1" && pwd)
engine=$(cd "$2" && pwd)
mkdir -- "$3"
report=$(cd "$3" && pwd)
python3 -IB "$package/check.py" --source "$checkout" --sse-patcher "$package/apply_server_patch.py" \
    > "$report/source.json"
unset K2RT41_LIB K2RT41_CONFIG K2RT41_LAYERS K2RT41_ROWWISE K2RT41_CPU_TIMING K2RT41_CACHE
unset K2RT42_PROFILE K2RT42_ROUTE_HIST K2RT42_STEP_LOG K2RT42_LAYER_TYPES K2RT42_EMBED_ADVICE
export LD_LIBRARY_PATH="$engine"
ldd -r "$engine/libllama.so.1" "$engine/libggml-cpu.so.1" > "$report/ldd.txt" 2>&1
! grep -E 'undefined symbol|not found' "$report/ldd.txt"
includes=(-I"$checkout/include" -I"$checkout/ggml/include" -I"$package")
links=(-L"$engine" -l:libllama.so.1 -l:libggml.so.1 -l:libggml-cpu.so.1 -l:libggml-base.so.1 -ldl -pthread)

c++ -std=c++17 -O2 -Wall -Wextra -Werror "${includes[@]}" \
    "$package/tests/graph-probe.cpp" "${links[@]}" -o "$report/graph-probe"
"$report/graph-probe" >"$report/untraced.f32" 2>"$report/untraced.log"
K2RT42_PROFILE=1 K2RT42_ROUTE_HIST=1 "$report/graph-probe" >"$report/traced.f32" 2>"$report/traced.log"
cmp "$report/untraced.f32" "$report/traced.f32"
test ! -s "$report/untraced.log"
grep -Eq '^K2RT42_OPS graph=0 layer=3 op=SQR count=1 ' "$report/traced.log"
grep -Eq '^K2RT42_EMBED graph=0 kind=token count=1 rows=4 logical_weight_bytes=16384 .*fault_samples=1$' "$report/traced.log"
grep -Eq '^K2RT42_EMBED graph=0 kind=ple count=1 rows=4 logical_weight_bytes=256 .*fault_samples=1$' "$report/traced.log"
grep -Eq '^K2RT42_ROUTES graph=0 layer=3 rows=4 rejected=0 hits=224:1,.*255:1$' "$report/traced.log"
python3 -IB "$package/profile-report.py" "$report/traced.log" > "$report/profile.json"

c++ -std=c++17 -O2 -Wall -Wextra -Werror "${includes[@]}" -shared -fPIC \
    "$package/tests/mock.cpp" -o "$report/mock.so"
c++ -std=c++17 -O2 -Wall -Wextra -Werror "${includes[@]}" \
    "$package/tests/probe.cpp" "${links[@]}" -o "$report/row-probe"
printf 'mock\n' > "$report/mock.cfg"
export K2RT41_LIB="$report/mock.so" K2RT41_CONFIG="$report/mock.cfg" K2RT41_LAYERS=7
"$report/row-probe" series >"$report/series.f32" 2>"$report/series.log"
K2RT41_ROWWISE=1 "$report/row-probe" rows >"$report/rows.f32" 2>"$report/rows.log"
cmp "$report/series.f32" "$report/rows.f32"
grep -F 'event=summary attempted=4 completed=4 failed=0' "$report/rows.log"
for entry in '7:' '7:7:iq2_s' '7:3:iq2_s' '7,37:37:iq3_xxs,'; do
    output="$report/invalid-${entry%%:*}-${entry#*:}"
    if K2RT41_LAYERS="${entry%%:*}" K2RT42_LAYER_TYPES="${entry#*:}" "$report/row-probe" rows \
        >"$output.f32" 2>"$output.log"; then
        exit 1
    fi
    ! grep -q 'event=open\|event=top8' "$output.log"
    test ! -s "$output.f32"
done
python3 -IB "$package/tests/tools.py"
printf 'MAIN42 graph profile, legacy rows, negative tests and offline tools passed.\n' | tee "$report/result.txt"
