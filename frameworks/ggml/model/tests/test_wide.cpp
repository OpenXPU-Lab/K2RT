// SPDX-License-Identifier: Apache-2.0
#include "fake.hpp"
#include "wide.hpp"

int main(){
    exercise(1,true);
    U ok=0,bad=0;
#ifdef K2RT_WIDE_LONG
    for(U m:{128u,129u})for(U length:{m,512u,768u,1024u})for(U fault=0;fault<=17;++fault){
#else
    assert(!wide_model::supported(768,128) && !wide_model::supported(1024,129));
    for(U m:{128u,129u})for(U length:{m,512u})for(U fault=0;fault<=16;++fault){
#endif
        Run r;
        r.cfg.capacity=std::max(512u,length);
        if(fault==17)r.cfg.capacity=length>512?512:768;
        r.cfg.max_rows=m;
        r.m.cache.resize(r.cfg.capacity);
        auto driver=r.start();
        U heads=0,received=0,observed=0;
        const U batches=(length+m-1)/m;
        const U final=(batches-1)*m;
        auto lookup=[&](U p,U n){
            assert(p==received && n==std::min(m,length-p));
            if(p==final)r.m.fault=fault;
            Floats x(n*width);
            for(U j=0;j<n;++j)x[j*width]=float(1+p+j);
            if(p==final && fault==14)x[0]=NAN;
            return x;
        };
        auto head=[&](const Floats &h,U n){
            assert(n==std::min(m,length-received));
            ++heads;
            require(heads!=batches || fault!=10,"head failure");
            Floats z(3*n);
            for(U i=0;i<n;++i)z[i*3]=h[i*width];
            if(heads==batches && fault==11)z.back()=NAN;
            if(heads==batches && fault==12)z.pop_back();
            return z;
        };
        auto sink=[&](const Floats &h,const Floats &z){
            require(heads!=batches || fault!=13,"host write failure");
            U n=std::min(m,length-received);
            assert(h.size()==n*width && z.size()==3*n);
            for(U j=0;j<n;++j){
                ++received;
                assert(z[3*j]==float(received*(received+1)/2));
                assert(h[j*width+width-1]==z[3*j]);
            }
        };
        auto obs=[&](U p,U n,const auto &v,U emitted){
            assert(p==observed*m && emitted==p+n && n==std::min(m,length-p));
            assert(v.execution.base.progress.committed==1 && v.delivered && v.downloaded_bytes==n*row);
            ++observed;
        };
        auto run=[&]{wide_model::evaluate(driver,fault==15?511:length,fault==16?65:m,3,lookup,head,sink,obs);};
        if(!fault || fault==6){
            run();
            assert(r.m.calls==batches && r.p.revision==1+5*batches && observed==batches && !r.m.ledger.truncations);
            assert(received==length && r.m.cache[length-1]==length && r.m.ledger.written_bytes==length*3*1024);
            reject(run);assert(r.m.calls==batches);
            ++ok;
        }else{
            reject(run);++bad;
            if(fault>=15){assert(!r.m.calls);continue;}
            assert(r.m.calls==(fault==14?batches-1:batches) && observed==batches-1);
            if(fault>=10 && fault<=13)assert(r.p.committed==length && received==final);
            reject([&]{driver.truncate(0);});
            assert(!r.m.ledger.truncations);
        }
    }
    std::printf("PASS wide host %u successful mock trajectories, %u faults, no retry\n",ok,bad);
}
