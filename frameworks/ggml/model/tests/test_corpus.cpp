// SPDX-License-Identifier: Apache-2.0
// Existing Stack 1.3 fake, with stale cache contents across cuts.
#define K2RT_CORPUS 1
#include "fake.hpp"
#include "wide.hpp"

int main(){
    exercise(1,true);
    for(U n:{0u,1u,511u,513u,6145u,6656u})reject([&]{wide_model::count_blocks(n);});
    for(U blocks=1;blocks<=12;++blocks){
        Run r;
        r.cfg.max_rows=128;
        r.cfg.capacity=512;
        r.m.cache.resize(512);
        auto driver=r.start();
        U received=0,cuts=0,calls=0;
        auto head=[](const Floats &h,U n){
            Floats z(n*3);
            for(U j=0;j<n;++j)z[3*j]=h[j*width];
            return z;
        };
        auto run=[&]{
            wide_model::corpus(driver,blocks*512,3,[&]{
                ++cuts;
                assert(cuts*512==received && driver.position()==0);
                // Truncation moves a cursor only. The next row must ignore stale KV.
                assert(r.m.cache[511]==float(cuts));
            },[&](U at,U n){
                assert(at==received && n==128 && at%512==driver.position());
                return Floats(n*width,float(at/512+1));
            },head,[&](const Floats &h,const Floats &z){
                assert(z.size()==3*128 && h.size()==width*128);
                for(U j=0;j<128;++j){
                    float expected=float((received/512+1)*(received%512+1));
                    assert(z[3*j]==expected && h[(j+1)*width-1]==expected);
                    ++received;
                }
            },[&](U at,U n,const auto &report,U published){
                assert(at==calls*128 && n==128 && published==received && received==at+n);
                assert(report.delivered && report.downloaded_bytes==n*row);
                ++calls;
            });
        };
        run();
        assert(driver.position()==512 && r.p.revision==1+5*calls+cuts && cuts==blocks-1);
        assert(calls==blocks*4 && r.m.calls==calls && r.m.ledger.truncations==cuts);
        assert(received==512*blocks && r.m.ledger.discarded_rows==received-512);
        reject(run);
        assert(r.m.calls==calls);
    }
    for(U fault:{6u,1u,3u,10u}){
        Run r;
        r.cfg.max_rows=128;
        r.cfg.capacity=512;
        r.m.cache.resize(512);
        auto driver=r.start();
        U saved=0;
        auto head=[](const Floats &,U n){return Floats(n*3);};
        auto run=[&]{
            wide_model::corpus(driver,1024,3,[]{},[&](U at,U n){
                if(at==384 && fault==6)r.m.fault=6;
                if(at==512)r.m.fault=fault;
                return Floats(n*width);
            },head,[&](const Floats &,const Floats &){
                require(saved!=4 || fault!=10,"archive failure");
                ++saved;
            },[](U,U,const auto &,U){});
        };
        reject(run);
        assert(saved==4 && r.m.calls==(fault==6?4u:5u));
        assert(driver.position()==((fault==6)?512u:((fault==10)?128u:0u)));
        reject([&]{driver.truncate(0);});
        reject(run);
        assert(r.m.calls==(fault==6?4u:5u));
    }
    std::puts("PASS corpus host: 1..12 blocks, 6 invalid lengths, 4 stopped owners");
}
