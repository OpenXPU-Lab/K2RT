# SPDX-License-Identifier: Apache-2.0
"""Materialize the common library bindings in an isolated MAIN46 build."""
from pathlib import Path
import sys

def replace(text, old, new):
    if text.count(old)!=1:
        raise ValueError('Unexpected provider source around '+old[:48])
    return text.replace(old,new)

def integrate(src):
    for name in ('dispatch.cpp','moe45.cpp'):
        text=src[name]
        text=replace(text,'const auto submit = Clock::now();',
                     'k2rt::kl1::StreamBatch stream(session);\n        const auto submit = Clock::now();')
        text=replace(text,'report.native_status = k2rt_v04_launch(session, pd, cmd.kernel,',
                     'report.native_status = stream.enqueue_checked(pd, cmd.kernel,')
        text=replace(text,'report.native_status = k2rt_v04_wait(session, pd);',
                     'report.native_status = stream.complete();')
        src[name]='#include "stream_batch.h"\n'+text
    text=src['q6.hpp']
    text=text[:text.index('struct Q6KInfo')] + text[text.index('inline void call'):]
    text=text[:text.index('    void submit()')]+text[text.index('};\ninline void input'):]
    text=text[:text.index('    try {')]+'''    k2rt::kl1::StreamBatch stream(bank[0].s);
    for(unsigned i=0;i<domains;i++) {
        const auto &v=bank[i];
        require(v.rows>0);
        call(stream.enqueue_checked(i,v.quant,v.enc.data(),v.enc.size()),"quant");
        call(stream.enqueue_checked(i,v.mat,v.dot.data(),v.dot.size()),"onchip");
    }
    call(stream.complete(),"head wait");
'''+text[text.index('    for(unsigned i=0;i<domains;i++)bank[i].get'):]
    src['q6.hpp']='#include "stream_batch.h"\n#include "native_weight.h"\n'+text
    text=src['owner.inc']
    start=text.index('            const size_t half=src.size()/2;')
    stop=text.index('            check(packed.size()',start)
    src['owner.inc']=text[:start]+'''            namespace kl=k2rt::kl1;
            constexpr kl::WeightKey key{kl::WeightLayout::q6_k_w8_k16,K,N/2};
            kl::Bytes raw{};
            kl::NativeWeight layout{};
            check(kl::describe(key,layout)==kl::WeightStatus::ok &&
                  layout.planes[1].offset==v.w.bytes &&
                  kl::raw_shard(key,N,pd*(N/2),{src.data(),src.size()},raw)==kl::WeightStatus::ok,
                  "head layout");
            Buf packed;
            check(kl::pack_owned(key,raw,{},packed)==kl::WeightStatus::ok,"head pack");
'''+text[stop:]
    src['resident.cpp']=replace(src['resident.cpp'],'''            check(pack43_gu(gate.data(),up.data(),gu_wsd.data()),"WSD GU pack");
            check(pack43_down(down.data(),down_wsd.data()),"WSD Down pack");''','''            namespace kl=k2rt::kl1;
            check(kl::pack({kl::WeightLayout::iq3_s_wsd_gate_up,2048,1024},
                  {gate.data(),gate.size()},{up.data(),up.size()},
                  {gu_wsd.data(),gu_wsd.size()})==kl::WeightStatus::ok,"WSD GU pack");
            check(kl::pack({kl::WeightLayout::iq3_s_wsd_down,512,2048},
                  {down.data(),down.size()},{},{down_wsd.data(),down_wsd.size()})
                  ==kl::WeightStatus::ok,"WSD Down pack");''')
    return src

names=('resident.cpp','owner.inc','q6.hpp','dispatch.cpp','moe45.cpp')
if __name__=='__main__':
    folder=Path(sys.argv[1])
    updated=integrate({n:(folder/n).read_text(encoding='utf8') for n in names})
    for name,text in updated.items():
        (folder/name).write_bytes(text.encode('utf8'))
