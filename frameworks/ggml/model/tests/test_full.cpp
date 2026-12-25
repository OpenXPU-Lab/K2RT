// SPDX-License-Identifier: Apache-2.0
#include "fake.hpp"
#include "prefix.hpp"

int main(){
    exercise(1,true);
    for(U fault=0;fault<=16;++fault){
        Run r;
        r.cfg.capacity=512;
        r.m.cache.resize(512);
        auto driver=r.start();
        U heads=0,received=0,observations=0;
        auto lookup=[&](U p,U n){
            assert(n==64 && p==received);
            if(p==448)r.m.fault=fault;
            Floats x(n*width);
            for(U j=0;j<n;++j)x[j*width]=float(1+p+j);
            if(p==448 && fault==14)x[0]=NAN;
            return x;
        };
        auto head=[&](const Floats &h,U n){
            assert(n==64);
            ++heads;
            require(heads!=8 || fault!=10,"head failure");
            Floats z(3*n);
            for(U i=0;i<n;++i)z[i*3]=h[i*width];
            if(heads==8 && fault==11)z.back()=NAN;
            if(heads==8 && fault==12)z.pop_back();
            return z;
        };
        auto sink=[&](const Floats &h,const Floats &z){
            require(heads!=8 || fault!=13,"host write failure");
            assert(h.size()==64*width && z.size()==3*64);
            for(U j=0;j<64;++j){
                ++received;
                assert(z[3*j]==float(received*(received+1)/2));
                assert(h[j*width+width-1]==z[3*j]);
            }
        };
        auto obs=[&](U p,const auto &v,U n){
            assert(p==observations*64 && n==p+64 && v.execution.base.progress.committed==1);
            assert(v.delivered && v.downloaded_bytes==64*row);
            ++observations;
        };
        auto run=[&]{prefix_model::evaluate(driver,fault==15?511:fault==16?513:512,3,lookup,head,sink,obs);};
        if(fault==0 || fault==6){
            run(); // Mock fault 6 would reject a truncate. No truncate is allowed.
            assert(r.m.calls==8 && r.p.revision==41 && observations==8 && !r.m.ledger.truncations);
            assert(received==512 && r.m.cache.back()==512 && r.m.ledger.written_bytes==512*3*1024);
            reject(run);assert(r.m.calls==8);
        }else{
            reject(run);
            if(fault>=15){assert(!r.m.calls);continue;}
            assert(r.m.calls==(fault==14?7u:8u) && observations==7);
            if(fault>=10 && fault<=13)assert(r.p.committed==512 && received==448);
            reject([&]{driver.truncate(0);});
            assert(!r.m.ledger.truncations);
        }
    }
    std::puts("PASS all 512 positions, no cut, 15 failures, 2 repeated-use refusals");
}
