#include "../../../runtime/kv_cache/resident.hpp"
#include <array>
#include <fstream>

using namespace k2rt::kv;
using Bytes=std::vector<uint8_t>;
template<class F> void reject(F f) {
    try { f(); } catch(const std::runtime_error &) { return; }
    throw std::logic_error("accepted invalid request");
}
// Two synthetic physically reversed pages. FP16 block scales vary by group.
// Unused rows are poisoned, so any read past the last active token fails.
struct Fixture {
    static constexpr size_t head=272;
    Bytes k=Bytes(512*head,0xff),v=k,q=Bytes(3*head);
    Table pages{256,head,257};
    static size_t physical(size_t t) { return t^256; }
    static int lane(size_t t,size_t d,int mode) {
        if(mode==1 && t==256) return 63-int(d%7);
        if(mode==2 && t==256) return 80;
        if(mode==0) return 2+int((d*7+t*11)%9);
        return int((t*17+d*11+mode)%61)-30;
    }
    static int power(size_t d,int mode) {
        return -6+int((d/32+mode)%2);
    }
    static void fill(uint8_t *p,size_t t,int mode) {
        for(size_t d=0;d<256;++d) {
            auto *group=p+34*(d/32);
            group[0]=0;
            group[1]=uint8_t((15+power(d,mode))*4);
            group[d%32+2]=uint8_t(lane(t,d,mode));
        }
    }
    Page page(size_t which) const {
        return {{k.data()+(1-which)*256*head,256*head,head},
                {v.data()+(1-which)*256*head,256*head,head}};
    }
    void append(size_t token) {
        fill(k.data()+physical(token)*head,token,1);
        fill(v.data()+physical(token)*head,token,2);
        pages.append(token,1,{page(token/256)});
    }
    static double value(size_t t,size_t d,int mode) {
        return std::ldexp(double(lane(t,d,mode)),power(d,mode));
    }
    static std::array<double,256> oracle(size_t end) {
        std::array<double,256> pv{};
        std::vector<double> scores(end);
        for(size_t j=0;j<end;++j) for(size_t d=0;d<256;++d)
            scores[j]+=value(end-1,d,0)*value(j,d,1)/16;
        double top=*std::max_element(scores.begin(),scores.end()), sum=0;
        for(size_t j=0;j<end;++j) {
            double p=std::exp(scores[j]-top);
            sum+=p;
            for(size_t d=0;d<256;++d) pv[d]+=p*value(j,d,2);
        }
        for(double &x:pv) x/=sum;
        return pv;
    }
};

int main(int argc,char **argv) {
    try {
        require(argc==2,"usage: boundary output_dir");
        Fixture fixture;
        auto &t=fixture.pages;
        for(size_t i=0;i<255;++i) fixture.append(i);
        reject([&]{t.append(256,1,{fixture.page(1)});});
        reject([&]{t.append(255,2,{fixture.page(0)});});
        reject([&]{auto p=fixture.page(0); --p.v.length; t.append(255,1,{p});});
        reject([&]{t.append(255,1,{fixture.page(1)});});
        std::string dir=argv[1];
        Resident card;
        card.open(dir+"/resident.json");
        Bytes q(272);
        reject([&]{card.attend(t,255,1,1,0,q);});
        reject([&]{card.attend(t,254,1,1,1,q);});
        reject([&]{card.attend(t,254,1,1,0,Bytes(271));});
        reject([&]{card.attend(t,254,1,1,0,q,129);});
        double worst=0;
        for(size_t end=255;end<=257;++end) {
            if(end>255) fixture.append(end-1);
            Fixture::fill(q.data(),end-1,0);
            auto result=card.attend(t,end-1,1,1,0,q);
            auto expected=Fixture::oracle(end);
            for(size_t d=0;d<256;++d) worst=std::max(worst,std::abs(result[d]-expected[d]));
            require(worst<=0.0005,"boundary numerical error");
            std::printf("n=%zu pages=%zu cumulative_max_abs=%.9g\n",end,t.pages.size(),worst);
        }
        t.truncate(255);
        reject([&]{card.attend(t,256,1,1,0,q);});
        fixture.append(255); fixture.append(256);
        for(size_t i=0;i<3;++i) Fixture::fill(fixture.q.data()+272*i,254+i,0);
        auto mixed=card.attend(t,254,3,1,0,fixture.q);
        for(size_t i=0;i<3;++i) {
            auto expected=Fixture::oracle(255+i);
            for(size_t d=0;d<256;++d) worst=std::max(worst,std::abs(mixed[i*256+d]-expected[d]));
        }
        card.finish();
        require(worst<=0.0005,"mixed causal attention error");
        std::printf("PASS queries=6 pairs=1536 controls=9 max_abs=%.9g\n",worst);
    } catch(const std::exception &e) {
        std::fprintf(stderr,"KV_FAIL %s\n",e.what());
        return 1;
    }
}
