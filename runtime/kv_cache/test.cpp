#include "paged.hpp"
#include <cstdio>
using namespace k2rt::kv;
template<class F> void bad(F f) {
    try { f(); } catch(const std::runtime_error &) { return; }
    throw std::logic_error("unexpected acceptance");
}

int main() {
    uint8_t x[]={1,12,2,20,3,28,4,36,5,44,6,52};
    auto page=[&](size_t offset) -> Page {
        return {{x+offset,3,2},{x+offset+1,3,2}};
    };
    Table seq(2,1,6);
    seq.append(0,3,{page(8),page(0)});
    bad([&]{seq.append(3,1,{page(4)});});
    bad([&]{seq.append(3,1,{{{x,1,2},{x,3,2}}});});
    bad([&]{seq.append(2,1,{page(0)});});
    seq.append(3,3,{page(0),page(4)});
    bad([&]{seq.append(6,1,{page(4)});});
    auto query=[&](size_t n) {
        float out;
        attention<1>(seq,n,1.0f,[](auto k){return float(*k);},
            [](auto v,float *out){*out=*v;},&out);
        return out;
    };
    double sum=0,norm=0;
    size_t count=0;
    for(int i:{8,10,0,2,4,6}) {
        sum+=std::exp(double(x[i]))*x[i+1];
        norm+=std::exp(double(x[i]));
        require(std::abs(query(++count)-sum/norm)<1e-5,"softmax discrepancy");
    }
    float ref=query(3);
    seq.truncate(3);
    bad([&]{query(4);});
    bad([&]{seq.truncate(4);});
    x[3]=255;
    require(query(3)==ref,"stale value leak");
    seq.append(3,1,{page(0)});
    require(query(4)>ref,"new suffix ignored");

    // One actual 256-wide Q8_0 head, one synthetic query at the final position.
    // Unit FP16 scales, only the first value lane is nonzero.
    constexpr size_t n=200000, slots=200192, row=272;
    Table longctx(256,row,slots);
    std::vector<uint8_t> data(2*slots*row,0);
    for(size_t p=0;p<slots/256;++p) {
        auto k=data.data()+(slots/256-1-p)*256*row*2;
        auto v=k+256*row;
        for(size_t i=0;i<256;++i) for(int j=0;j<8;++j) {
            k[i*row+34*j+1]=v[i*row+34*j+1]=0x3c;
            if (!j) v[i*row+2]=(p*256+i>=n ? 111 : (p*256+i)%5);
        }
        longctx.append(p*256,std::min(size_t(256),n-p*256),{{{k,256*row,row},{v,256*row,row}}});
    }
    size_t seen=0;
    float result[256];
    attention<256>(longctx,n,0.0625f,[&](auto k){++seen;return float(k[2]);},
        [](auto v,float *f){std::fill_n(f,256,0.0f);f[0]=v[2];},result);
    require(seen==n && result[0]==2,"long attention");
    std::printf("PASS scattered prefix rollback and short spans, synthetic single-head query rows=%zu pages=%zu slots=%zu result=%g\n",
                seen,longctx.pages.size(),slots,result[0]);
}
