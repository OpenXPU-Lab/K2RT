# SPDX-License-Identifier: Apache-2.0
"""Patch only a newly rendered Stack --groups output, never the source cache."""
from pathlib import Path
from hashlib import sha256
import sys

HERE=Path(__file__).resolve().parent
GUARD='#if defined(K2RT_STACK_CAPTURE69) && K2RT_STACK_CAPTURE69'
def one(s,a,b):
    if s.count(a)!=1:raise ValueError('anchor drift '+a[:48])
    return s.replace(a,b)

def inject(s,anchor,code,after=False):
    new='\n'+GUARD+'\n'+code.rstrip()+'\n#endif\n'
    return one(s,anchor,anchor+new if after else new+anchor)

def transform(state,group,prog):
    if 'capture69' in state+group+prog:raise ValueError('already applied')
    state=inject(state,'    Counts lane[2][2];','''    static uint32_t initial69() noexcept {
#if defined(K2RT_STACK_CAPTURE69_ENV) && K2RT_STACK_CAPTURE69_ENV
        const char *p=std::getenv("K2RT_STACK_CAPTURE69_MASK");
        if (!p) return 0;
        if (p[0]>='0' && p[0]<='9' && !p[1]) return uint32_t(p[0]-'0');
        if (p[0]=='1' && p[1]>='0' && p[1]<='5' && !p[2]) return 10u+uint32_t(p[1]-'0');
        return 16u; // invalid mask, rejected at program preflight
#else
        return 0;
#endif
    }
    uint32_t capture69=initial69();
    uint64_t captured69[2][2]{};''',True)
    group=inject(group,'        if (rc) return refuse(rc);',r'''    if (state.capture69&~15u) return refuse(K2RT_INVALID);
    const bool enabled69=(state.capture69 & (1u<<((qkv?0:2)+(rows==1?0:1))))!=0;
    if (enabled69) {
        const char *profile=std::getenv("KUNLUN_Q4_ACT_PROFILE");
        if (profile && profile[0]=='1' && !profile[1]) return refuse(K2RT_UNSUPPORTED);
        if (state.captured69[qkv?0:1][rows==1?0:1]==UINT64_MAX)
            return refuse(K2RT_INVALID);
        // A larger resident payload could carry EVO tails from load time.
        // Never silently accept it as a plain online reference.
        for (unsigned i=0;i<count;++i) {
            const auto a=plan[i].native->info();
            size_t exact=size_t(1152)*a.n;
#ifdef K2RT_MOCK70_PAD_BYTES
            // The in-memory no-SDK fixture accounts for one canary page
            // in both info() and common_q4_size(). Never set by the user.
            exact+=K2RT_MOCK70_PAD_BYTES;
#endif
            if (a.kp!=2048 || a.np!=a.n || a.scale_offset!=size_t(1024)*a.n ||
                a.payload_bytes!=exact) return refuse(K2RT_UNSUPPORTED);
        }
    }''',True)
    group=inject(group,'        kunlun::CommonQ4ActivationLease lease;',r'''        if (state.capture69 & (1u<<((qkv?0:2)+(rows==1?0:1)))) {
#include "capture69.inc"
        }''',True)
    prog=inject(prog,'    k2rt66::Counts before[4]{};',r'''    uint32_t selected69{};
    uint64_t before69[4]{};''',True)
    prog=inject(prog,'        const auto short_last=uint32_t(r.selection==K2RT_STACK_LAST && r.rows>1);',r'''        if (s.capture69&~15u) return K2RT_INVALID;
        selected69=s.capture69;
        for (unsigned i=0;i<4;++i) {
            before69[i]=s.captured69[i/2][i%2];
            if (before69[i]>UINT64_MAX-p.layers) return K2RT_INVALID;
        }''')
    prog=inject(prog,'            if (d.attempts!=request->selected[i] || d.declined>d.attempts ||',r'''            if (s.capture69!=selected69 || s.captured69[i/2][i%2]-before69[i]!=
                ((selected69&(1u<<i))?d.committed:0u)) ok=false;''')
    return state,group,prog

def apply(out,fixture=False):
    out=Path(out).resolve(strict=True)
    dst=out/'capture69.inc'
    src=[out/n for n in (('state.inc' if fixture else 'dense_q4.cpp'),'group66.inc','program66.inc')]
    if dst.exists() or any(p.is_symlink() or p.stat().st_nlink!=1 for p in src):
        raise ValueError('need fresh isolated output')
    data=[p.read_text(encoding='utf8') for p in src]
    if not fixture and '#define K2RT_STACK_GROUP66 1' not in data[0]:raise ValueError('render --groups first')
    for s,pin in zip(data[1:],('92d249d989c0d82fbd9761c145efb9f1d249bd4c4e67678b672f3d2a79e2c970',
                                '03a3e3f94de118ee47ca2edbd3c1c1ff97d233b5539fe793e7ad4f39f1a6dccf')):
        if sha256(s.encode()).hexdigest()!=pin:raise ValueError('unexpected 66 member')
    edits=transform(*data)
    with dst.open('xb') as fp:fp.write((HERE/'capture69.inc').read_bytes())
    for p,s in zip(src,edits):p.write_bytes(s.encode())

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('apply69.py ISOLATED_RENDERED_DIRECTORY')
    apply(sys.argv[1])
