#!/bin/sh
set -eu
d=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec /usr/bin/python3 -B -S "$d/window.py" "$d/../pool/k2rt-pool"

