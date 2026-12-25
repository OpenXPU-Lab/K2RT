#!/bin/bash
set -euo pipefail
python3 -B /app/profile.py check /rootlib /xre
readelf -d /app/bonsai |grep NEEDED
readelf -d /app/libk2rt_pa.so |grep NEEDED
nm -D --defined-only /app/libk2rt_pa.so |grep ' pa_full_'
sha256sum /app/*
if python3 -B /app/profile.py check /rootlib /tmp 2>/out/wrong-xre.log;then exit 1;fi
if python3 -B /app/profile.py check /rootlib /xre --cpu /tmp 2>/out/wrong-cpu.log;then exit 1;fi
echo 'PASS linkage, missing XRE and missing CPU rejection. No SDK call.'
