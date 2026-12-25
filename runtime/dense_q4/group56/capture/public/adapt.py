# SPDX-License-Identifier: Apache-2.0
"""Add an opt-in group mode, or derive check/timing programs in a build copy."""
from pathlib import Path
import sys

def edit(s,x,y):
    if s.count(x)!=1:raise ValueError((x,s.count(x)))
    return s.replace(x,y)

def group(path):
    p=Path(path)
    s=p.read_text()
    if path=="ffn56.hpp":
        s=edit(s,"original=0, shared=1","original=0, shared=1, capture=2")
        s=edit(s,"c.mode!=Mode::shared","c.mode!=Mode::shared && c.mode!=Mode::capture")
        s=edit(s,"if(!kunlun::common_q4_prepare(","""if(c.mode==Mode::capture) {
            if(!kunlun::common_q4_first56(work,c.pd,c.gate.data,*w.gate.ptr,c.x.data,
                                         c.rows,c.generation,snapshot) ||
               !snapshot.matches(c.pd,2048,c.rows,f32,c.generation) || snapshot.chunks()!=1)
                return Status::gate;
        } else if(!kunlun::common_q4_prepare(""")
        s=edit(s,"if(!kunlun::common_q4_matmul_shared(work,c.pd,c.gate","if(c.mode==Mode::shared && !kunlun::common_q4_matmul_shared(work,c.pd,c.gate")
    elif path=="qkv56.hpp":
        s=edit(s,"c.mode!=f::Mode::shared","c.mode!=f::Mode::shared && c.mode!=f::Mode::capture")
        s=edit(s,"if(!kunlun::common_q4_prepare(","""const bool capture=c.mode==f::Mode::capture;
        if(capture) {
            if(!kunlun::common_q4_first56(work,c.pd,c.q.data,*w.q.ptr,c.x.data,
                                         c.rows,c.generation,l) ||
               !l.matches(c.pd,2048,c.rows,f32,c.generation) || l.chunks()!=1)
                return Status::query;
        } else if(!kunlun::common_q4_prepare(""")
        s=edit(s,"for(int i=0;i<3;++i)\n            if(!kunlun::common_q4_matmul_shared","for(int i=int(capture);i<3;++i)\n            if(!kunlun::common_q4_matmul_shared")
    elif path=="chain56.hpp":
        s=edit(s,"group.mode!=f::Mode::shared","group.mode!=f::Mode::shared && group.mode!=f::Mode::capture")
        s=edit(s,"size_t(share)*(ffn?2u:3u)","size_t(share)*(ffn?2u:3u)+size_t(group.mode==f::Mode::capture)*(ffn?1u:2u)")
    else: raise ValueError(path)
    p.write_text(s)

def bench(op):
    ffn=op=="ffn"
    p=Path("bench.cpp")
    s=p.read_text()
    prefix="f" if ffn else "k2rt::ffn56"
    s=edit(s,f"'{chr(65)}'?{prefix}::Mode::original:{prefix}::Mode::shared",
           f"'A'?{prefix}::Mode::shared:{prefix}::Mode::capture")
    s=edit(s,"const auto pre=ctx->","const auto before=kunlun::common_q4_counts56();\n            const auto pre=ctx->")
    s=edit(s,"pre.prepare_calls+size_t(arm=='B')","pre.prepare_calls+size_t(arm=='A')")
    s=edit(s,"pre.prepared_matmuls+"+("2" if ffn else "3")+"*size_t(arm=='B')",
           "pre.prepared_matmuls+"+("2" if ffn else "3")+"-size_t(arm=='B')")
    s=edit(s,"read_ns+=ns([&]{","""const auto after=kunlun::common_q4_counts56();
            require(after.ready-before.ready==size_t(arm=='A') &&
                    after.handoffs-before.handoffs==size_t(arm=='B') &&
                    after.done-before.done==3 &&
                    after.m1-before.m1==size_t(m==1)*NQ &&
                    after.pp-before.pp==size_t(m>1)*NQ,"first56 launch witness");
            read_ns+=ns([&]{""".replace("NQ","2" if ffn else "1"))
    s=edit(s,r'<<",\"events\":[";',r'<<",\"A\":\"prepare\",\"B\":\"capture\",\"projection_waits\":3,\"prepare_waits_AB\":[1,0],\"quant_per_group\":NQ,\"events\":[";'.replace("NQ","2" if ffn else "1"))
    p.write_text(s.replace('phase("'+op+'56_', 'phase("'+op+'cap56_')
                  .replace('"'+op+'56_A"', '"'+op+'cap56_A"').replace('"'+op+'56_B"', '"'+op+'cap56_B"'))
    p=Path("build.sh")
    p.write_text(p.read_text().replace("/"+op+"56","/"+op+"cap56"))

if __name__=="__main__":
    for file in ("ffn56.hpp","qkv56.hpp","chain56.hpp"):group(file)
    if len(sys.argv)==2:
        if sys.argv[1] not in ("ffn","qkv"):raise ValueError(sys.argv[1])
        bench(sys.argv[1])
