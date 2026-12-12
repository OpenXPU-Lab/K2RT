#include "host.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

using Kernel=void(const unsigned*,const unsigned*,unsigned*,unsigned);
extern "C" { Kernel gather_line,gather_bulk,scatter_line,scatter_bulk,transpose_line,transpose_bulk; }
constexpr unsigned max_tiles=33, poison=0x24a52ba5;
alignas(64) std::array<unsigned,256*max_tiles+32> input,output;
alignas(64) std::array<unsigned,16*max_tiles+32> indices;
unsigned cl,core,geometry,reads,writes,read_bytes,written_bytes,active;
unsigned cluster_id(){return cl;}
unsigned core_id(){return core;}
unsigned core_num(){return geometry;}
void check(bool ok){if(!ok)std::abort();}
bool inside(const void* ptr,const unsigned* base,size_t extent,size_t n){
    auto p=reinterpret_cast<uintptr_t>(ptr), b=reinterpret_cast<uintptr_t>(base);
    return p>=b && p%64==0 && n<=extent && p-b<=extent-n;
}
void GM2LM(const unsigned* src,unsigned* dst,size_t n){
    check(reinterpret_cast<uintptr_t>(dst)%64==0 && (n==64 || n==1024));
    check(inside(src,input.data()+16,active*1024,n) || inside(src,indices.data()+16,active*64,n));
    ++reads;read_bytes+=n;std::memcpy(dst,src,n);
}
void LM2GM(const unsigned* src,unsigned* dst,size_t n){
    check(inside(dst,output.data()+16,1024*active,n) && n==1024 && reinterpret_cast<uintptr_t>(src)%64==0);
    ++writes;written_bytes+=n;std::memcpy(dst,src,n);
}
int main(){
    Kernel* ks[]={gather_line,gather_bulk,scatter_line,scatter_bulk,transpose_line,transpose_bulk};
    std::mt19937 rng(61212);
    for(auto& v:input)v=rng();
    unsigned cases=0;
    for(unsigned n:{0u,1u,15u,16u,17u,33u}) for(unsigned op=0;op<6;++op) for(unsigned neg=0;neg<4;++neg){
        output.fill(poison);indices.fill(poison);
        auto expected=output;
        for(unsigned t=0;t<n;++t){
            auto p=indices.begin()+16+16*t;
            for(unsigned j=0;j<16;++j)p[j]=j;
            std::shuffle(p,p+16,rng);
            if(neg==1 && t==0)p[4]=p[5];
            if(neg==2 && t==0)p[4]=16;
            if(neg==3 || (t==0 && (neg==1||neg==2) && op<4))continue;
            for(unsigned r=0;r<16;++r)for(unsigned c=0;c<16;++c){
                const unsigned dst=op<2?r*16+c:op<4?p[r]*16+c:c*16+r;
                const unsigned src=op<2?p[r]*16+c:r*16+c;
                expected[16+t*256+dst]=input[16+t*256+src];
            }
        }
        auto in_before=input;auto ix_before=indices;
        geometry=neg==3?15:16;active=n;reads=writes=read_bytes=written_bytes=0;
        for(cl=0;cl<4;++cl)for(core=0;core<16;++core)ks[op](input.data()+16,indices.data()+16,output.data()+16,n);
        unsigned tiles=(neg==3?0:n),valid=tiles-((neg==1||neg==2)&&op<4&&n?1:0);
        check(output==expected && input==in_before && indices==ix_before);
        check(reads==(op<4?tiles:0)+(op%2?1:16)*valid && writes==valid);
        check(read_bytes==(op<4?tiles*64:0)+1024*valid && written_bytes==1024*valid);
        ++cases;
    }
    std::printf("host mock: %u cases, 6 linked implementations, all bytes, guards and transfer counts matched\n",cases);
}
