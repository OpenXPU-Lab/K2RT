# SPDX-License-Identifier: Apache-2.0
"""Run in a disposable FFN56 copy. Requires sibling FIRST56 adapter."""
from pathlib import Path
import sys
from adapt import edit,group

for file in ("ffn56.hpp","qkv56.hpp","chain56.hpp"): group(file)
p=Path("ffn56.hpp")
s=edit(p.read_text(),"shared=1, capture=2","shared=1, capture=2, duo=3")
s=edit(s,"c.mode!=Mode::capture","c.mode!=Mode::capture && !(c.mode==Mode::duo && c.rows==1)")
s=edit(s,"    } else {\n        kunlun::CommonQ4ActivationLease snapshot;", """    } else if(c.mode==Mode::duo) {
        if(!kunlun::common_q4_duo56(work,c.pd,c.gate.data,c.up.data,*w.gate.ptr,*w.up.ptr,
                                    nullptr,c.x.data,c.generation))return Status::gate;
    } else {
        kunlun::CommonQ4ActivationLease snapshot;""")
p.write_text(s)
p=Path("qkv56.hpp")
s=edit(p.read_text(),"c.mode!=f::Mode::capture","c.mode!=f::Mode::capture && !(c.mode==f::Mode::duo && c.rows==1)")
s=edit(s,"const bool capture=c.mode==f::Mode::capture;","const bool duo=c.mode==f::Mode::duo;\n        const bool capture=c.mode==f::Mode::capture || duo;")
s=edit(s,"        const Status failure[]","""        if(duo){
            if(!kunlun::common_q4_duo56(work,c.pd,c.k.data,c.v.data,*w.k.ptr,*w.v.ptr,
                                        &l,c.x.data,c.generation))return Status::key;
            return Status::ok;
        }
        const Status failure[]""")
p.write_text(s)
p=Path("chain56.hpp")
s=edit(p.read_text(),"group.mode!=f::Mode::capture","group.mode!=f::Mode::capture && group.mode!=f::Mode::duo")
s=edit(s,"    const int m=int(group.x.rows);","    if(group.mode==f::Mode::duo && group.x.rows!=1)return K2RT_UNSUPPORTED;\n    const int m=int(group.x.rows);")
s=edit(s,"    size_t projections=0,prepares=0,shared=0,rejected=0;","    size_t projections=0,prepares=0,shared=0,rejected=0,pairs=0;")
s=edit(s,"    int status;","    const auto pairs=audit?kunlun::common_q4_duo56_count():0;\n    int status;")
s=edit(s,"        if(audit->projections!=3","""        const bool duo=group.mode==f::Mode::duo;
        audit->pairs=kunlun::common_q4_duo56_count()-pairs;
        if(audit->pairs!=size_t(duo) || audit->projections!=3""")
s=edit(s,"*(ffn?1u:2u))","*(ffn?1u:2u)+size_t(duo && !ffn)*2u)")
p.write_text(s)

def bench(op):
    ff=op=="ffn"
    p=Path("bench.cpp")
    s=edit(p.read_text(),"const auto m=number(argv[plan?3:4],1,512);","const auto m=number(argv[plan?3:4],1,1);")
    s=edit(s,'diag?"AB":"ABABBABAAB"','diag?"ABC":"ABCABBABAABBCCBCBBCACCACAAC"')
    s=edit(s,"events.reserve(10);","events.reserve(27);")
    a=s.index("            call.mode=")
    b=s.index("\n",a)
    s=s[:a]+"""            using Mode=k2rt::ffn56::Mode;
            call.mode=arm=='A'?Mode::original:arm=='B'?Mode::capture:Mode::duo;
            const bool duo=arm=='C',cap=arm=='B';"""+s[b:]
    s=edit(s,f'phase(arm==\'A\'?"{op}56_A":"{op}56_B");',f'''const auto counts=kunlun::common_q4_counts56();
            const auto pairs=kunlun::common_q4_duo56_count();
            phase(arm=='A'?"{op}duo56_A":arm=='B'?"{op}duo56_B":"{op}duo56_C");''')
    a=s.index('                pre.prepare_calls+')
    b=s.index("            read_ns+=",a)
    s=s[:a]+"""                pre.prepare_calls==post.prepare_calls &&
                pre.prepared_matmuls+CONSUME==post.prepared_matmuls,"activation counts");
            const auto now=kunlun::common_q4_counts56();
            require(now.pp==counts.pp && now.ready==counts.ready &&
                now.m1-counts.m1==(arm=='A'?3u:NQ) &&
                now.handoffs-counts.handoffs==HANDOFF &&
                now.done-counts.done==(duo?1u:3u) &&
                kunlun::common_q4_duo56_count()-pairs==size_t(duo),"V7 counts");
""".replace("CONSUME","size_t(cap)" if ff else "size_t(cap||duo)*2").replace("NQ","2u" if ff else "1u").replace("HANDOFF","size_t(cap)" if ff else "size_t(cap||duo)")+s[b:]
    s=edit(s,r'<<",\"events\":[";',r'<<",\"arms\":[\"original\",\"capture\",\"duo\"],\"projection_waits\":[3,3,2],\"slot59\":[N59],\"slot57\":[3,NQ],\"duo\":[0,0,1],\"events\":[";'.replace("N59","2,2,1" if ff else "3,3,2").replace("NQ","2,2" if ff else "1,1"))
    p.write_text(s.replace(op+"56_",op+"duo56_").replace(op+"56 ",op+"duo56 "))
    p=Path("build.sh")
    s=edit(p.read_text(),"for m in 1 3 127 128 129 511 512","for m in 1")
    p.write_text(s.replace("/"+op+"56","/"+op+"duo56").replace(" 513;"," 2;"))

if len(sys.argv)==2:
    if sys.argv[1] not in ("ffn","qkv"):raise ValueError(sys.argv[1])
    bench(sys.argv[1])
