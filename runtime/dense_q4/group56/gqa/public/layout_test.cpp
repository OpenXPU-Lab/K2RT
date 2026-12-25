// SPDX-License-Identifier: Apache-2.0
#include "views56.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
int main(){
    using namespace k2rt::gqa56;
    Plan p;
    int cases=0;
    const auto token=Storage::token_major;
    for(auto storage:{token,Storage::head_major})for(int m:{1,3,127,128,129,511,512}){
        for(int s:{512,1024,2048}) {
            assert(make(m,s,1.f/std::sqrt(128.f),storage,p));
            const auto& a=p.op;
            assert(a.q.ne[2]/a.k.ne[2]==8 && a.mask.nb[1]==4*s);
            for(int h=0;h<16;h++)for(int j=0;j<s;j++){
                const size_t off=a.k.nb[1]*j+a.k.nb[2]*(h/8);
                assert(off==size_t(storage==token?2*j+h/8:(h/8)*s+j)*256 && off+256<=p.kv_bytes);
            }
            for(int first=0;first<m;first+=128){
                const int last=std::min(first+128,m);
                assert(size_t(last*a.q.nb[1])<=p.q_bytes && size_t(last*a.y.nb[2])<=p.y_bytes &&
                       size_t(last*a.mask.nb[1])<=p.mask_bytes);
            }
            cases++;
        }
    }
    assert(!make(1,513,1,token,p) && !p.kv_bytes);
    assert(!make(129,128,1,token,p));
    assert(!make(513,1024,1,token,p));
    assert(!make(1,32,NAN,token,p));
    assert(!make(1,32,0,token,p));
    setenv("KUNLUN_LARGE_PP","0",1);
    assert(!make(512,512,1,token,p));
    std::printf("GQA56 real descriptor cases=%d negative=6; no device launch\n",cases);
}
