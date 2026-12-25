// Exercise the very same kernel body with bounded, aligned host copies.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#define __device__
#define __global__
#define __local__
#define _global_ptr_
static unsigned cl, core, count, copies;
static unsigned cluster_id(){return cl;}
static unsigned core_id(){return core;}
static unsigned core_num(){return count;}
static const void *expected_src[3], *expected_dst;
static size_t lengths[3];
static void transfer(const void *src, void *dst, size_t n, bool store) {
    assert(copies<3 && store==(copies==2) && n==lengths[copies]);
    assert(!(uintptr_t(src)%64 || uintptr_t(dst)%64 || n%64));
    assert(store ? dst==expected_dst : src==expected_src[copies]);
    std::memcpy(dst,src,n);
    ++copies;
}
#define GM2LM(a,b,n) transfer(a,b,n,false)
#define LM2GM(a,b,n) transfer(a,b,n,true)
#include "project.xpu"
static void read_file(const char *name,void *dst,size_t n) {
    std::ifstream f(name,std::ios::binary);
    assert(f.read((char*)dst,n) && f.peek()==EOF);
}
int main(int argc,char **argv) {
    assert(argc==4);
    constexpr size_t W=16*PAIR_WORDS;
    alignas(64) unsigned xb[1280+64],wb[W+64],yb[256+64],gold[256];
    read_file(argv[3],gold,sizeof(gold));
    for(unsigned off: {16u,32u,48u}){
        unsigned *x=xb+off,*w=wb+off,*y=yb+off;
        std::memset(xb,0xa2,sizeof(xb)); std::memset(wb,0xb3,sizeof(wb));
        std::memset(yb,0xc4,sizeof(yb));
        read_file("x.bin",x,5120); read_file(argv[2],w,4*W);
        std::vector<unsigned> orig_x(xb,xb+1344),orig_w(wb,wb+W+64);
        for(unsigned n: {15u,16u,17u}) {
            count=n;
            for(cl=0;cl<5;cl++) for(core=0;core<16;core++) {
                const unsigned worker=4*cl+core;
                const bool active=cl<4 && core<4 && count==16;
                copies=0;
                if(active) {
                    expected_src[0]=x; expected_src[1]=w+PAIR_WORDS*worker;
                    expected_dst=y+16*worker;
                    lengths[0]=5120; lengths[1]=4*PAIR_WORDS; lengths[2]=64;
                }
                ENTRY(x,w,y);
                assert(copies==(active?3u:0u));
            }
        }
        assert(!std::memcmp(y,gold,sizeof(gold)));
        assert(!std::memcmp(xb,orig_x.data(),sizeof(xb)) && !std::memcmp(wb,orig_w.data(),sizeof(wb)));
        for(unsigned i=0;i<320;++i) if(i<off || i>=off+256) assert(yb[i]==0xc4c4c4c4u);
    }
    std::printf("PASS %s %s 3 layouts x 240 worker calls, all output + guards, 32 rows\n",argv[1],argv[2]);
}
