#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd "$(mktemp -d)"
ulimit -c 0
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -pthread "$d/sim.cpp" -o sim
python3 -IB - <<'PY'
import subprocess,signal
subprocess.run(['./sim'],check=True)
for fault,expected,rc in [
    ('issue','stage=wave102 submitted=4 complete=0 status=91',-signal.SIGABRT),
    ('wait','stage=drain submitted=5 complete=0 status=90',-signal.SIGABRT),
    ('second','stage=drain submitted=3 complete=2 status=90',-signal.SIGABRT),
    ('stream','marker mismatch output=2',72),
    ('overwrite','marker mismatch output=0',72)]:
    r=subprocess.run(['./sim',fault],capture_output=True,text=True)
    if r.returncode!=rc or expected not in r.stderr:raise ValueError((fault,r.returncode,r.stderr))
    print(fault,'detected',r.stderr.strip())
PY
