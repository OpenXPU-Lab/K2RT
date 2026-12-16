# SPDX-License-Identifier: Apache-2.0
"""Add bounded L8/L17 post-SDNN diagnostics to a staged MAIN46 provider."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
stage=Path(sys.argv[1])
native=stage/"resident.cpp"
owner=stage/"gdn_owner.inc"
r=native.read_text(encoding="utf8")
s=owner.read_text(encoding="utf8")
anchor='rc(gdn.download_y(sequence,output.data()+offset),"GDN Y");'
if (s.count(anchor)!=1 or r.count('#include "gdn46_native.h"')!=1
        or (stage/"out_probe.h").exists()):
    raise ValueError("unexpected staged GDN source")
s=s.replace(anchor,anchor+'''
            received+=gdn46::out_probe(il,rows,[&](const char* role){return gdn.view(il,role);},
                [&](gdn46::View v,void* dst) {
                    rc(k2rt_v04_download(s,pd,v.id,v.offset,dst,v.bytes),"GDN out probe read");
                });
''')
r=r.replace('#include "gdn46_native.h"','#include "gdn46_native.h"\n#include "out_probe.h"')
owner.write_text(s,encoding="utf8",newline="\n")
native.write_text(r,encoding="utf8",newline="\n")
(stage/"out_probe.h").write_bytes((H/"out_probe.h").read_bytes())
