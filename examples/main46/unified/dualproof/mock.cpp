// SPDX-License-Identifier: Apache-2.0
#include "q6.hpp"
#include <cassert>
#include <fstream>
#include <string>

static std::vector<std::string> actions;
static unsigned pending=0;
static void add(char tag,unsigned pd) { actions.push_back(std::string(1,tag)+char('0'+pd)); }
extern "C" int k2rt_v04_upload(k2rt_v04_session*,uint32_t pd,uint64_t,uint64_t,const void*,uint64_t n) {
    assert(n==8192); add('u',pd); return 0;
}
extern "C" int k2rt_v04_download(k2rt_v04_session*,uint32_t pd,uint64_t,uint64_t,void *out,uint64_t n) {
    assert(n==496640 && !pending); add('d',pd);
    std::fill_n(static_cast<float *>(out),n/4,static_cast<float>(pd+1)); return 0;
}
extern "C" int k2rt_v04_launch(k2rt_v04_session*,uint32_t pd,uint64_t kernel,const k2rt_v04_arg*,size_t n) {
    assert((kernel==3 && n==5) || (kernel==4 && n==7));
    add(kernel==3?'q':'m',pd); pending|=1u<<pd; return 0;
}
extern "C" int k2rt_v04_wait(k2rt_v04_session*,uint32_t pd) {
    assert((pending>>pd)&1); pending&=~(1u<<pd); add('w',pd); return 0;
}

int main() {
    q644::Weights bank[2]{};
    for(unsigned i=0;i<2;i++){
        auto &v=bank[i];
        v.s=reinterpret_cast<k2rt_v04_session*>(1);v.pd=i;v.quant=3;v.mat=4;v.rows=q644::N/2;
        v.x={1,0,8192,K2RT_V04_PTR,0};
        v.dot[0]={2,0,496640,K2RT_V04_PTR,0};
    }
    std::vector<float> x(2048),y(248320);
    const std::vector<std::string> serial{"u0","u1","q0","m0","w0","q1","m1","w1","d0","d1"};
    const std::vector<std::string> parallel{"u0","u1","q0","m0","q1","m1","w0","w1","d0","d1"};
    unsigned seq=0;
    for(unsigned r=1;r<=4;r++){
        {
            std::ofstream file(std::getenv("K2RT42_Q6_DUALPROOF"));
            file<<r<<'\n';
        }
        for(unsigned n=0;n<7;n++){
            actions.clear();
            q644::run(bank,2,x.data(),y.data());
            const bool split=n && ((seq%4==0)||(seq%4==3));
            if(n) ++seq;
            assert(actions==(split?serial:parallel));
            assert(y.front()==1 && y[q644::N/2-1]==1 && y[q644::N/2]==2 && y.back()==2);
            std::fprintf(stderr,"K44 head ns=999999999999 launch_ns=1 wait_ns=1 upload_ns=1 download_ns=1\n");
        }
    }
}
