#!/bin/bash
set -euo pipefail
umask 077
d=$(dirname "$0")
export LD_LIBRARY_PATH="$d:$LD_LIBRARY_PATH"
exec python3 -B "$d/transfer.py" "$1"
