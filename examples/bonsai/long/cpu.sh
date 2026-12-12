#!/bin/bash
set -euo pipefail
ulimit -c 0
build=$1
result=$2
n=$3
chunk=$4
prefix=$5
mode=$6
base="${K2RT_BONSAI_ROOT:?set K2RT_BONSAI_ROOT}"
bin="${K2RT_BONSAI_CPU_BIN:?set K2RT_BONSAI_CPU_BIN}"
model="${K2RT_BONSAI_MODEL:?set K2RT_BONSAI_MODEL}"
[[ $mode == cpu || $mode == native ]]
mkdir "$result"
if [[ $n == 16 ]]; then
    prompt=$base/prompt.txt
elif [[ $n == 256 ]]; then
    prompt=$result/prompt.txt
    cat "$base/prompt.txt" "$base/batch-stage/prompt-b.txt" > "$prompt"
else
    exit 2
fi
sha256sum "$model" "$prompt" "$build/bonsai" > "$result/identity"
grep -q "^929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe " "$result/identity"
rc=0
env -i PATH=/usr/bin:/bin LC_ALL=C LD_LIBRARY_PATH="$bin" OMP_NUM_THREADS=2 \
    "$build/bonsai" "$model" "$prompt" "$n" 4 512 "$chunk" "$prefix" "$result" "$mode" \
    >"$result/stdout" 2>"$result/stderr" || rc=$?
echo "$rc" > "$result/rc"
tail -12 "$result/stderr"
if ((rc==0)); then cat "$result/run.jsonl"; fi
exit "$rc"
