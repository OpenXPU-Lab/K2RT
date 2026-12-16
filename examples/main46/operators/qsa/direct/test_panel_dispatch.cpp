// SPDX-License-Identifier: Apache-2.0
// Compile the real callback in its actual namespace with a recording owner.
#include "qsa46.hpp"
#include "qsa_selector.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

enum ggml_type { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I32 };
using ggml_fp16_t=uint16_t;
struct ggml_tensor {
    ggml_type type=GGML_TYPE_F32;
    std::array<int64_t,4> ne{1,1,1,1};
    std::array<size_t,4> nb{};
    std::array<ggml_tensor *,10> src{};
    void *data=nullptr,*buffer=nullptr;
};
static bool ggml_backend_buffer_is_host(void *) { return true; }
static float ggml_fp16_to_fp32(uint16_t v) {
    assert(v==0 || v==0x3c00);
    return v?1.0f:0.0f;
}

namespace k2rt_main41 {
// Same MoE name and value as the production callback's enclosing namespace.
constexpr unsigned slots=8;
static void require(bool p,const char *why) { if(!p) throw std::runtime_error(why); }
static bool host_contiguous(const ggml_tensor *,ggml_type,int64_t,int64_t) { return true; }
static void ggml_abort(const char *,int,const char *why) { throw std::runtime_error(why); }
#define GGML_ABORT(...) ggml_abort(__VA_ARGS__)

struct MockOwner {
    std::vector<unsigned> panels;
    void compute_qsa_direct(qsa46::Panel &p) {
        using namespace qsa46;
        unsigned maximum=0;
        for (unsigned r=0;r<rows;++r) {
            unsigned n=0;
            double sum=0;
            for (unsigned c=0;c<qsa46::slots;++c)
                if (p.mask[r*qsa46::slots+c]==0) {
                    ++n;
                    sum+=p.v[c];
                }
            maximum=std::max(maximum,n);
            assert(n>0);
            for (unsigned h=0;h<heads;++h)
                std::fill_n(p.y.data()+(h*rows+r)*dim,dim,static_cast<float>(sum/n));
        }
        panels.push_back(maximum);
    }
    int finish() { return 0; }
};
static MockOwner &runtime() { static MockOwner r; return r; }
#include "qsa_direct.inc"
}

template<class T>
static ggml_tensor tensor(ggml_type type,std::array<int64_t,4> dims,std::vector<T> &data) {
    ggml_tensor t;
    t.type=type;
    t.ne=dims;
    t.nb[0]=sizeof(T);
    for (unsigned i=1;i<4;++i) t.nb[i]=t.nb[i-1]*static_cast<size_t>(dims[i-1]);
    t.buffer=t.data=data.data();
    return t;
}

static void test(unsigned count,unsigned live,bool chunks,bool wide) {
    using namespace qsa46;
    if (chunks) setenv("K2RT46_QSA_DIRECT_CHUNKS","1",1); else unsetenv("K2RT46_QSA_DIRECT_CHUNKS");
    if (wide) setenv("K2RT46_QSA_DIRECT_WIDE","1",1); else unsetenv("K2RT46_QSA_DIRECT_WIDE");
    constexpr unsigned extent=256;
    std::vector<float> q(dim*heads*live), y(q.size(),-1), mask(extent*live,-INFINITY);
    std::vector<uint16_t> k(dim*kv_heads*extent), v(k.size());
    for (unsigned i=0;i<count;++i)
        if (i%2==0) std::fill_n(v.begin()+i*dim*kv_heads,dim*kv_heads,0x3c00);
    for (unsigned i=0;i<live;++i) std::fill_n(mask.begin()+i*extent,count,0.0f);
    auto qt=tensor(GGML_TYPE_F32,{dim,heads,live,1},q);
    auto kt=tensor(GGML_TYPE_F16,{dim,kv_heads,extent,1},k);
    auto vt=tensor(GGML_TYPE_F16,{dim,kv_heads,extent,1},v);
    auto mt=tensor(GGML_TYPE_F32,{extent,live,1,1},mask);
    auto yt=tensor(GGML_TYPE_F32,{dim*heads,live,1,1},y);
    yt.src={&qt,&kt,&vt,&mt};
    k2rt_main41::runtime().panels.clear();
    k2rt_main41::run_qsa_direct(&yt,0,4,reinterpret_cast<void *>(4));
    auto &actual=k2rt_main41::runtime().panels;
    std::vector<unsigned> expected;
    for (unsigned r=0;r<live;r+=8) for (unsigned c=0;c<count;c+=32) expected.push_back(std::min(32u,count-c));
    assert(actual==expected);
    const auto value=static_cast<float>((count+1)/2)/count;
    for (const auto f:y) assert(std::abs(f-value)<2e-7);
}

int main() {
    for (auto n:{29u,30u,31u,32u}) test(n,1,false,false);
    for (auto n:{33u,37u,65u,128u}) test(n,1,true,false);
    test(32,5,false,false);
    test(65,17,true,true);
    std::puts("QSA callback namespace, panel counts and output passed in 10 cases");
}
