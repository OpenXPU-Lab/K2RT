#include "host_simd.h"
#include <cfenv>
#include <cstdio>
#include <random>
extern "C" void k2rt_simd_add256(const unsigned*,const unsigned*,unsigned*);
unsigned sim_cluster,sim_core,sim_copies,sim_vectors;

static bool nanbits(unsigned v){return (v&0x7fffffffU)>0x7f800000U;}
int main(){
    std::fesetround(FE_TONEAREST);
    alignas(64) unsigned a[256],b[256],y[288],gold[256];
    const unsigned special[]={0U,0x80000000U,1U,0x80000001U,0x007fffffU,0x00800000U,
        0x7f7fffffU,0x7f800000U,0xff800000U,0x7f800011U,0xffe04242U,0x3f800000U,0x33800000U};
    std::mt19937 rng(2771);
    for (unsigned test=0;test<256;++test){
        for(unsigned i=0;i<256;++i){
            a[i]=test==0 ? special[(i/13)%13] : rng();
            b[i]=test==0 ? special[i%13] : rng();
            float x,w;
            std::memcpy(&x,a+i,4);std::memcpy(&w,b+i,4);
            volatile float sum=x+w;
            float s=sum;std::memcpy(gold+i,&s,4);
        }
        for(auto &v:y)v=0x4adeadbeU;
        sim_copies=sim_vectors=0;
        for(sim_cluster=0;sim_cluster<4;++sim_cluster)for(sim_core=0;sim_core<16;++sim_core){
            unsigned before=sim_copies;
            k2rt_simd_add256(a,b,y+16);
            assert(sim_copies-before==(sim_core<4?3U:0U));
        }
        assert(sim_copies==48 && sim_vectors==32);
        for(unsigned i=0;i<16;++i) assert(y[i]==0x4adeadbeU && y[272+i]==0x4adeadbeU);
        for(unsigned i=0;i<256;++i)
            assert(y[16+i]==gold[i] || (nanbits(y[16+i]) && nanbits(gold[i]) && (y[16+i]&0x00400000U)));
    }
    std::puts("65536 binary32 outputs exact except NaN payload; each 256 values uses 32 simulated SIMD adds and 48 disjoint line transfers");
}
