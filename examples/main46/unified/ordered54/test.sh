#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c --quiet SHA256SUMS
python3 -B account/test_account.py
python3 -B ordered/prompts/test_prompts.py
for s in native/*.sh graph/*.sh ordered/provider/*.sh ordered/graph/*.sh; do bash -n "$s"; done
if [ "$#" -eq 1 ]; then bash graph/test.sh "$1"; fi
