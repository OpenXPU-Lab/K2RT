#include <cassert>
#include <cstdint>
#include <cstring>
#define __device__
#define __global__
#define __local__
#define _global_ptr_
static unsigned cl,core,count=16;
static unsigned cluster_id(){return cl;}
static unsigned core_id(){return core;}
static unsigned core_num(){return count;}
static const void *ptr[3];
static size_t extent[3], transfers[3];
static void move_line(const void *src,void *dst,size_t len,bool write){
    assert(!(uintptr_t(src)%64 || uintptr_t(dst)%64 || len%64));
    unsigned i=write?2:len==2112?1:0;
    uintptr_t address=uintptr_t(write?dst:src), base=uintptr_t(ptr[i]);
    assert(address>=base && address-base<extent[i] && len<=extent[i]-(address-base));
    transfers[i]+=len;
    std::memcpy(dst,src,len);
}
#define GM2LM(a,b,n) move_line(a,b,n,false)
#define LM2GM(a,b,n) move_line(a,b,n,true)
#include "project.xpu"
extern "C" void emulate_iq2(const unsigned *req,const unsigned *arena,float *out){
    unsigned tiles=req[0]<=64?req[0]:0;
    ptr[0]=req; ptr[1]=arena; ptr[2]=out;
    extent[0]=7232;extent[1]=33792*tiles;extent[2]=1024*tiles;
    std::memset(transfers,0,sizeof(transfers));
    for(cl=0;cl<4;++cl) for(core=0;core<16;++core) k2rt_iq2_down(req,arena,out);
}
#ifdef IQ_TEST
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
alignas(64) static unsigned req[7232/4],arena[2162688/4];
alignas(64) static float dst[16384+32],gold[16384];
static void load(const std::string &path,void *data,size_t bytes) {
    FILE *f=fopen(path.c_str(),"rb");
    assert(f && fread(data,1,bytes,f)==bytes && fgetc(f)==EOF && !ferror(f) && !fclose(f));
}
static void check(unsigned t){
    std::memset(dst,0xcc,sizeof(dst));
    emulate_iq2(req,arena,dst+16);
    size_t n=1024*t;
    for(size_t i=0;i<sizeof(dst);++i) if(i<64 || i>=64+n)
        assert(reinterpret_cast<unsigned char*>(dst)[i]==0xcc);
    assert(transfers[0]==(t?2752:64)*16 && transfers[1]==t*33792 && transfers[2]==n);
    if(t) assert(!std::memcmp(dst+16,gold,n));
}
int main(){
    std::mt19937 rng(20261211);
    unsigned cases=0;
    auto test=[&](float a,int b,float c) {
        float got=add_scaled(a,b,c), expected=std::fma(a,float(b),c);
        if(as_bits(got)!=as_bits(expected)) {
            std::fprintf(stderr,"%a * %d + %a = %a expected %a\n",a,b,c,got,expected);
            std::abort();
        }
        ++cases;
    };
    for(float a:{0.f,-0.f,1.f,-1.f}) for(float c:{0.f,-0.f}) for(int b:{0,-1,1}) test(a,b,c);
    for(unsigned i=0;i<1000000;++i) {
        auto scale=[&](){return as_float((rng()&0x807fffffu)|((63+rng()%104)<<23));};
        float a=scale();
        int dot=int(rng()%10834625u)-5417312;
        float c=i%3==0 ? -a*float(dot) : scale()*float(int(rng()%10834625u)-5417312);
        test(a,dot,c);
    }
    for(unsigned h=0;h<0x7c00;++h){
        float expected=h<1024?std::ldexp(float(h),-24):std::ldexp(1.f+float(h&1023)/1024.f,int(h>>10)-15);
        assert(as_bits(expected)==as_bits(half_scale(h)));
    }
    for(unsigned t:{1u,64u}){
        std::string root=t==1?"/replay/":"/replay/full-";
        load(root+"request.bin",req,sizeof(req));
        load(root+"arena.bin",arena,33792*t);
        load(root+"result.bin",gold,1024*t);
        assert(req[0]==t);
        check(t);
        for(unsigned i=0;i<1056*t;++i) std::swap(arena[i],arena[i+7392*t]);
        for(unsigned i=1;i<=8;++i) if(req[i]==0 || req[i]==7) req[i]=7-req[i];
        check(t);
        std::swap(req[1],req[2]);
        emulate_iq2(req,arena,dst+16);
        assert(std::memcmp(dst+16,gold,1024*t));
        req[1]=req[2]; check(0);
        req[1]=8; check(0);
        req[0]=0; check(0);
        req[0]=65; check(0);
        count=15; emulate_iq2(req,arena,dst+16);
        assert(!transfers[0] && !transfers[1] && !transfers[2]); count=16;
        std::printf("tiles=%u words=%u direct+permuted exact, wrong-route differs, 5 negative controls\n",t,256*t);
    }
    std::printf("fma=%u half_scales=%u transport=mock\n",cases,0x7c00);
}
#endif
