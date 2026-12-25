// SPDX-License-Identifier: Apache-2.0
#include "fixture.hpp"
#include "sim.inc"
struct Tensor4Layout {int ne[4],nb[4],type;};
struct Flash4Layout {Tensor4Layout q,k,v,y,mask;};
static void require(bool ok){kv57::need(ok);}
#include "scope.inc"
int main(){
    using namespace kv57;
    Block57 *owner=nullptr;
    for(int m:{129,255,256,257,511,512,513,1024})for(int half:{0,1}){
        Case w({1024,m,2,half,5});
        const int bytes=half?2:4;
        Flash4Layout parent{};
        parent.mask={{1024,m,1,1},{bytes,w.ms,m*w.ms,m*w.ms},half};
        parent.q.ne[1]=m;parent.y.ne[2]=m;
        parent.k={{128,1024,2,1},{2,w.ks,w.kh,w.ks*1024},1};
        parent.v={{128,1024,2,1},{2,w.vs,w.vh,w.vh*2},1};
        const void *k=w.x.data()+w.ko,*v=w.x.data()+w.vo;
        auto mask=w.x.data()+w.mo;
        Block57 b{k,v,mask,parent};
        int runs=0;
        {
            Borrow57 scope(owner,&b);
            for(int q=0;q<m;q+=128){
                Flash4Layout p=parent;
                int n=std::min(128,m-q);
                p.q.ne[1]=p.y.ne[2]=p.mask.ne[1]=n;
                auto here=mask+q*w.ms;
                need(!b.part(v,k,here,p) && !b.part(k,v,here+4,p));
                need(owner==&b && b.part(k,v,here,p));
                if(q)need(!b.consume(k,v,p.k,p.v,w.y.data()+4,n));
                if(!q){run(w);++runs;}
                need(b.consume(k,v,p.k,p.v,w.y.data(),n));
                need(!b.part(k,v,here,p));
                need(w.y==w.expect);
            }
            need(runs==1 && b.next==m);
        }
        need(!owner);
        try{Borrow57 scope(owner,&b);throw 1;}catch(int){need(!owner);}
    }
    // One key becomes visible only to the final query. Reading just the first
    // child mask produces a different maximum even on clean finite input.
    for(int half:{0,1}){
        Case f({512,129,2,half,0});
        auto a=f.x.data()+f.mo+128*f.ms+511*(half?2:4);
        std::memset(a,0,half?2:4);
        f.seen[511]=true;
        run(f,true);
        uint32_t k=0;std::memcpy(&k,f.y.data()+Case::peak,4);
        need(k==oracle(0x7bff) && k!=oracle(f.maxk));
        // Non-finite K/V only in inaccessible slots cannot affect scan or reduce.
        Case poison({512,17,2,half,0});
        for(auto start:{poison.ko,poison.vo})for(int row=17;row<512;row++)
            for(int j=0;j<poison.ks;j+=2){
                const uint16_t val=(j%4)?0xfc00:0x7e91;
                std::memcpy(poison.x.data()+start+row*poison.ks+j,&val,2);
            }
        run(poison);
    }
    need(!masked_reads);
    std::cout<<"PASS scope, whole-mask union 16 cases, split negative 2, masked NaN/Inf 2\n";
}
