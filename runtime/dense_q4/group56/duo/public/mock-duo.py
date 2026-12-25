# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from adapt import edit
p=Path("mock-state.inc")
s=edit(p.read_text(),"return const_cast<unsigned char*>(bytes.data());","return reinterpret_cast<void*>((uintptr_t(bytes.data())+255)&~uintptr_t(255));")
s=edit(s,"return bytes.size();","return bytes.size()-256;")
s=edit(s,"    uint64_t epoch=0;\n","    CommonQ4ActivationStatistics& stats=test_acts;\n    uint64_t epoch=0;\n")
s=edit(s,"    int id=-1,last_rows","    CommonQ4Statistics& stats=test_stats;\n    int id=-1,last_rows")
s=s.replace("bytes.resize(aligned(","bytes.resize(256+aligned(").replace("bytes.resize(1);","bytes.resize(257);")
p.write_text(s+'\n#include "launch-test.inc"\n')
p=Path("mock.cpp")
s=edit(p.read_text(),"k,n,k,n,pd,0,b","k,n,k,n,pd,size_t(k)*n/2,b")
p.write_text(s)
p=Path("test.cpp")
s=edit(p.read_text(),"            ++pass;",r"""
            g.mode=f::Mode::duo;order.clear();
            if(m==1){
                source56=x.p+64;
                for(int i=0;i<2;i++){
                    int j=i+!ff;
                    expect56[i][0]=reinterpret_cast<void*>(g.out[j].allocation.base);
                    const auto* w=static_cast<const CommonQ4Weight*>(g.weights[j].common);
                    expect56[i][1]=w->data(); expect56[i][2]=w->w8_scales_data();
                }
                for(int i=0;i<(ff?4:3);i++){
                    auto r=g.out[i].allocation;
                    std::memset(reinterpret_cast<void*>(r.base),0x55,r.bytes);
                }
                int beforePairs=pairLaunches;
                assert(c::run(api,&ctx,k,g,&ev)==K2RT_OK && order==(ff?"GUHD":"GUD"));
                assert(ev.inner==0 && ev.pairs==1 && !ev.prepares && ev.shared==(ff?0:2));
                assert(pairLaunches==beforePairs+1 && pairWaits==pairLaunches);
                offset=0;
                for(int i=0;i<(ff?4:3);i++){
                    auto r=g.out[i].allocation;
                    assert(!std::memcmp(golden.data()+offset,reinterpret_cast<void*>(uintptr_t(r.base)),r.bytes));
                    offset+=r.bytes;
                }
                order.clear();
                auto deny56=[&](const c::Group& bad){
                    assert(c::run(api,&ctx,k,bad)!=K2RT_OK && order.empty() && pairLaunches==beforePairs+1);
                    ++negative;
                };
                auto bad=g;bad.weights[1].generation++;deny56(bad);
                bad=g;bad.out[ff?0:2]=g.out[1];deny56(bad);
                bad=g;bad.weights[1]=g.weights[ff?0:2];deny56(bad);
            }else{
                assert(c::run(api,&ctx,k,g,&ev)==K2RT_UNSUPPORTED && order.empty());++negative;
            }
            g.mode=f::Mode::shared;
            ++pass;""")
s=edit(s,'    std::printf("K2RT',r'''    assert(pairLaunches==3 && pairWaits==3);
    std::printf("DUO56 pair launches=%d waits=%d\n",pairLaunches,pairWaits);
    std::printf("K2RT''')
p.write_text(s)
