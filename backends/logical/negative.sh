#!/usr/bin/env bash
set -euo pipefail
# Run from the K2RT root. Never target the SDK-linked worker.
mock=$(realpath "$1/mock")
testdir=$(mktemp -d)
cp "$mock/"{libk2rt.so,libk2rt_card.so,k2rt-card-worker} "$testdir/"
if ! grep -aq K2RT_MOCK_FAIL "$testdir/k2rt-card-worker"; then exit 1; fi
g++ -std=c++17 -Wall -Wextra -Werror -pthread -O2 -Iinclude backends/logical/admission.cpp \
    -L"$testdir" -lk2rt_card -Wl,-rpath,'$ORIGIN' -o "$testdir/admission"
cd "$testdir"
mv k2rt-card-worker mock-owner
cat > k2rt-card-worker <<'EOF'
#!/bin/bash
unset K2RT_MOCK_FAIL
export K2RT_TEST_VISIBLE_PD="$1"
if [[ "$1" = 1 ]]; then
    export K2RT_MOCK_FAIL="$K2RT_PD1_NEGATIVE"
    case "$K2RT_PD1_NEGATIVE" in
        rank-absent) export K2RT_TEST_VISIBLE_PD=0 ;;
        ids-duplicate) unset K2RT_TEST_VISIBLE_PD ;;
    esac
fi
exec ./mock-owner "$@"
EOF
chmod +x k2rt-card-worker mock-owner
./admission
