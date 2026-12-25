#include "paged.hpp"
#include "bridge.hpp"
#include "emulate.cpp"
#include <fstream>
#include <cstdlib>
#include <iostream>
#include <memory>

using namespace k2rt::paged_q8;
using k2rt::kv::Table;

static Bytes read(const char *path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    assert(f && f.tellg()>0);
    Bytes data(size_t(f.tellg()));
    f.seekg(0); f.read((char*)data.data(),data.size());
    assert(f);
    return data;
}
struct Guard {
    size_t len;
    std::unique_ptr<uint8_t,decltype(&std::free)> storage;
    uint8_t *p;
    Guard(size_t n):len(n),storage((uint8_t*)std::aligned_alloc(64,n+128),&std::free),
                    p(storage.get()+64){
        assert(n && n%64==0);
        std::memset(p-64,0xcc,n+128);
    }
    ~Guard(){
        for(int i=0;i<64;++i) assert(p[i-64]==0xcc && p[len+i]==0xcc);
    }
    bool load(size_t off,const uint8_t *src,size_t n) {
        assert(n && off%64==0 && n%64==0 && off<=len && n<=len-off);
        std::memcpy(p+off,src,n);
        return true;
    }
    std::vector<float> run(const Bytes &req,size_t n) {
        Guard q(req.size()),y(n*4);
        q.load(0,req.data(),req.size());
        Bytes before(p,p+len);
        auto x=(const unsigned*)q.p;
        auto a=(const unsigned*)p;
        auto out=(float*)y.p;
        for(unsigned nc:{15u,17u}) {
            count=nc;
            emulate_q8(x,a,out);
        }
        count=16; cl=4; core=0;
        k2rt_paged_q8(x,a,out);
        for(unsigned i=0;i<y.len;++i) assert(y.p[i]==0xcc);
        emulate_q8(x,a,out);
        assert(!std::memcmp(q.p,req.data(),req.size()) && !std::memcmp(p,before.data(),len));
        return std::vector<float>(out,out+n);
    }
};
static int rejected=0;
struct Transport {
    Guard &buf;
    size_t writes=0,calls=0;
    size_t capacity(size_t layer) {assert(layer==0);return buf.len;}
    bool write(size_t layer,size_t off,const uint8_t *src,size_t n) {
        assert(layer==0); writes+=n; return buf.load(off,src,n);
    }
    std::vector<float> submit(size_t layer,const Bytes &req,size_t words) {
        assert(layer==0); ++calls; return buf.run(req,words);
    }
};
template<class Fn> static void reject(Fn fn) {
    try {fn();} catch(const std::runtime_error &) {++rejected;return;}
    assert(false);
}
int main() {
    auto q=read("/capture/q.q8"),k=read("/capture/k.q8"),v=read("/capture/v.q8");
    auto pack=read("/replay/request.bin"),pages=read("/replay/arena.bin"),gold=read("/replay/result.bin");
    Table t(16,1088,16);
    Cache cache(8,4,6,{1,0});
    Guard g(cache.arena_size());
    size_t uploaded=0;
    auto write=[&](size_t off,const uint8_t *p,size_t n){uploaded+=n;return g.load(off,p,n);};
    auto submit=[&](const Bytes &req,size_t n){return g.run(req,n);};
    auto append=[&](unsigned start,unsigned len) {
        t.append(start,len,{{{k.data(),k.size(),1088},{v.data(),v.size(),1088}}});
        cache.append(t,write);
    };
    append(0,7);append(7,9);
    assert(uploaded==pages.size() && pages.size()==g.len && !std::memcmp(g.p,pages.data(),g.len));
    auto actual=cache.attend(8,8,q,[&](const Bytes &req,size_t n){assert(req==pack);return submit(req,n);});
    assert(gold.size()==actual.size()*4 && !std::memcmp(gold.data(),actual.data(),gold.size()));
    std::ofstream f("/out/actual.f32",std::ios::binary);
    f.write((const char*)actual.data(),gold.size());f.close();assert(f);
    // Every future physical row is poisoned with invalid scales. Prefix must
    // be bit-identical even though all 16 tokens have already been committed.
    for(unsigned pos=8;pos<15;++pos) {
        for(unsigned h=0;h<4;++h) for(unsigned j=pos+1;j<16;++j)
            std::memset(g.p+64+(h*8+j-8)*576,0xff,576);
        Bytes one(q.begin()+(pos-8)*6528,q.begin()+(pos-7)*6528);
        auto prefix=cache.attend(pos,1,one,submit);
        assert(!std::memcmp(prefix.data(),gold.data()+(pos-8)*24576,24576));
        g.load(0,pages.data(),g.len);
    }
    cache.truncate(11); t.truncate(11);
    reject([&]{cache.attend(8,8,q,submit);});
    append(11,5);assert(uploaded==g.len+5*4*576);
    assert(cache.attend(8,8,q,submit)==actual);
    // Diagnostic hook with a borrowed non-trivial Q stride and exact captured
    // packed Q. The fixture has no raw Q before quantization. Use indices to
    // select the captured bytes instead of assuming a rounding algorithm.
    struct FakeTensor {void *data; size_t ne[3],nb[3];};
    std::vector<float> x(24*16*256);
    auto first=cache.attend(0,8,q,submit);
    std::vector<float> graph=first;
    graph.insert(graph.end(),actual.begin(),actual.end());
    for(size_t h=0;h<24;++h) for(size_t i=0;i<16;++i) x[(h*16+i)*256]=float(i%8*24+h);
    FakeTensor queries{x.data(),{256,16,24},{4,1024,16384}};
    FakeTensor dest{graph.data(),{256,24,16},{4,1024,24576}};
    Guard fresh(g.len);
    Transport transport{fresh};
    Bridge<Transport> hook(transport,{{1,0}},8);
    auto quantizer=[&](const float *a,uint8_t *b,int n) {
        assert(n==256); std::memcpy(b,q.data()+unsigned(a[0])*272,272);
    };
    hook.apply(t,0,16,0,&queries,&dest,quantizer);
    assert(transport.writes==g.len && transport.calls==2 && hook.words==2*actual.size());
    queries.ne[1]=8; dest.ne[2]=8;
    dest.data=graph.data()+actual.size();
    hook.apply(t,8,8,0,&queries,&dest,quantizer);
    assert(transport.writes==g.len+8*4*576 && transport.calls==3 && hook.words==3*actual.size());
    graph.back()+=10;
    graph[actual.size()]+=1.e-5f;
    auto before=graph;
    reject([&]{hook.apply(t,8,8,0,&queries,&dest,quantizer);});
    reject([&]{hook.apply(t,8,8,0,&queries,&dest,quantizer);});
    assert(before==graph);
    reject([&]{cache.truncate(17);});
    reject([&]{cache.append(t,write);});
    reject([&]{cache.attend(8,9,q,submit);});
    reject([&]{cache.attend(8,1,q,submit);});
    reject([&]{Cache bad(8,4,6,{0,0});});
    reject([&]{Cache bad(8,4,6,{1,2});});
    reject([&]{Cache bad(256,4,6,std::vector<uint32_t>(783));});
    reject([&]{Cache bad(8,4,5,{0,1});});
    for(unsigned value:{0x7c,0x80,0xff}) {
        Bytes bad=q;
        if(value==0x80) bad[2]=128; else bad[1]=value;
        reject([&]{cache.attend(8,8,bad,submit);});
    }
    Cache failed(8,4,6,{0,1});
    reject([&]{failed.append(t,[](size_t,const uint8_t*,size_t){return false;});});
    reject([&]{failed.append(t,write);});
    reject([&]{cache.attend(8,8,q,[](const Bytes&,size_t){return std::vector<float>();});});
    reject([&]{cache.attend(8,8,q,submit);});

    // Uniform Q/K and a signed ramp in V. Analytic mean detects lost or
    // duplicated rows, including tails, map cache refills and the last slot.
    const unsigned rows=200192;
    Bytes zeros(272*rows),values(272*rows),q0(272*2);
    std::vector<double> prefix(rows+1);
    for(unsigned i=0;i<rows;++i) {
        int x=int(i%127)-63;
        prefix[i+1]=prefix[i]+x;
        for(unsigned b=0;b<8;++b) {
            auto p=values.data()+i*272+b*34;
            p[1]=0x3c; std::memset(p+2,uint8_t(x),32);
        }
    }
    std::vector<uint32_t> map(782); std::iota(map.rbegin(),map.rend(),0);
    Table tab(rows,272,rows);
    tab.append(0,rows,{{{zeros.data(),zeros.size(),272},{values.data(),values.size(),272}}});
    Cache long_kv(256,1,2,map);
    Guard buf(long_kv.arena_size());
    long_kv.append(tab,[&](size_t off,const uint8_t *p,size_t n){return buf.load(off,p,n);});
    for(unsigned n:{1u,255u,256u,257u,4096u,4097u,200000u,200003u,200192u}) {
        auto y=long_kv.attend(n-1,1,q0,[&](const Bytes &r,size_t s){return buf.run(r,s);});
        for(auto value:y) assert(std::abs(value-prefix[n]/n)<1e-5);
        std::cout<<"synthetic n="<<n<<" mean="<<prefix[n]/n<<" actual="<<y[0]<<"\n";
    }
    double exp_error=0,inv_error=0;
    for(unsigned i=0;i<=200192;++i) {
        float d=float(i)*86.999f/200192;
        exp_error=std::max(exp_error,std::abs(pa_decay(d)/std::exp(-double(d))-1));
        inv_error=std::max(inv_error,std::abs(double(pa_inverse(i+1))*(i+1)-1));
    }
    assert(exp_error<2e-7 && inv_error<2e-7);
    std::cout<<"PASS real words="<<actual.size()<<" future_mutations=7 rejects="<<rejected
             <<" max_relative_exp="<<exp_error<<" max_relative_inverse="<<inv_error<<"\n";
}
