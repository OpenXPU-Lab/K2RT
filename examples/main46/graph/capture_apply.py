"""Apply after the pinned graph adapter, to an isolated working source copy."""
from pathlib import Path
import sys

H=Path(__file__).resolve().parent
src=Path(sys.argv[1]).resolve()/"src"
target=src/"moe-main41.h"
s=target.read_text(encoding="utf8")
for a,b in (
    ('#include "abi41.h"','#include "abi41.h"\n#include "gdn_capture.h"'),
    ("    Gdn gdn_ = nullptr;","    Gdn gdn_ = nullptr;\n    k2rt46_eval::Capture capture_gdn_;"),
    ('        if (!gdn_) gdn_ = symbol<Gdn>("k2rt46_gdn_v1");',
     '        if (!gdn_) gdn_ = symbol<Gdn>("k2rt46_gdn_v1");\n        auto captured = capture_gdn_.begin(layer,count,x,r,s);'),
    ('        require(status == 0, "GDN provider failed");',
     '        require(status == 0, "GDN provider failed");\n        capture_gdn_.finish(captured,y,nr,ns);'),
):
    if s.count(a)!=1: raise ValueError(a)
    s=s.replace(a,b)
h=src/"gdn_capture.h"
if h.exists(): raise ValueError("capture header already exists")
h.write_bytes((H/"gdn_capture.h").read_bytes())
target.write_text(s,encoding="utf8",newline="\n")
