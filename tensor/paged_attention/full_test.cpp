// Exercise the complete 9 x 16 schedule with real Q8 byte samples tiled
// over positions. Expected PV for each shape comes from host reference.
#include "full_hook.hpp"
#include "emulate.cpp"
#include <cassert>
#include <iostream>
using Bytes=std::vector<uint8_t>;
static Bytes readfile(const char *p) {
    std::ifstream s(p,std::ios::binary);
    Bytes result{std::istreambuf_iterator<char>(s),{}};
    assert(!result.empty());return result;
}
int main() {
    try {
        auto k=readfile("/capture/k.q8"),v=readfile("/capture/v.q8"),q=readfile("/capture/q.q8");
        auto kk=k,vv=v;
        k.insert(k.end(),kk.begin(),kk.end());v.insert(v.end(),vv.begin(),vv.end());
        std::vector<k2rt::kv::Table> tables(16,{8,1088,24});
        struct Tensor {void *data;size_t ne[3],nb[3];};
        std::vector<float> x(8*24*256);
        for(size_t i=0;i<192;++i)x[i*256]=float(i);
        auto pack=[&](const float *src,uint8_t *dst,int n) {
            assert(n==256);std::memcpy(dst,q.data()+unsigned(*src)*272,272);
        };
        bonsai::Hook hook; hook.init();
        for(unsigned pos:{0,8,16,17,18,8,16,17,18}) {
            const unsigned n=pos<16?8:1;
            Tensor query{x.data(),{256,n,24},{4,24576,1024}};
            for(unsigned l=0;l<16;++l) {
                auto &t=tables[l];t.truncate(pos);
                auto base=(pos/8)*8*1088;
                t.append(pos,n,{{{k.data()+base,8*1088,1088},{v.data()+base,8*1088,1088}}});
                std::vector<float> y(n*6144);
                for(unsigned i=0;i<n;++i) for(unsigned h=0;h<24;++h) {
                    auto get=[](const uint8_t *p,unsigned j) {
                        uint16_t b=p[(j/32)*34]+256u*p[(j/32)*34+1];
                        int lane=p[(j/32)*34+2+j%32];
                        return std::ldexp(double((b&1023)+(b>=1024?1024:0)),b>=1024?(b>>10)-25:-24)
                              *(lane<128?lane:lane-256);
                    };
                    const auto z=q.data()+(i*24+h)*272;
                    double scores[24]={},peak=-1e100;
                    for(unsigned r=0;r<=pos+i;++r) {
                        auto key=k.data()+(r*4+h/6)*272;
                        for(unsigned d=0;d<256;++d)scores[r]+=get(z,d)*get(key,d)/16;
                        peak=std::max(peak,scores[r]);
                    }
                    double sum=0;
                    for(unsigned r=0;r<=pos+i;++r)sum+=(scores[r]=std::exp(scores[r]-peak));
                    for(unsigned d=0;d<256;++d) {
                        double a=0;
                        for(unsigned r=0;r<=pos+i;++r)a+=scores[r]*get(v.data()+(r*4+h/6)*272,d);
                        y[(i*24+h)*256+d]=float(a/sum);
                    }
                }
                Tensor dst{y.data(),{256,24,n},{4,1024,24576}};
                hook.apply(t,pos,n,l,&query,&dst,pack);
            }
        }
        hook.finish();
        std::cout<<"PASS 144 waves, recycled capture, independent double vs host transport max_abs="
                 <<hook.bridge->max_error<<" words="<<hook.bridge->words<<"\n";
    } catch(const std::exception &e){std::cerr<<e.what()<<"\n";return 1;}
}
