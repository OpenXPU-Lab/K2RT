#!/usr/bin/env python3
"""Apply the reviewed direct QSA patch after HC40 Joint, preserving its wide switch."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from apply_direct import graph

root=Path(sys.argv[1])
header=(root/"src/moe-main41.h").read_bytes()
if b"k2rt46_hc_shared_host_v1" not in header or b"k2rt46_gdn_v1" not in header:
    raise ValueError("expected HC40 plus GDN/Joint before the direct QSA overlay")
graph(root)
