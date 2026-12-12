#include "pipeline.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <limits>

static int fill(const void*,uint64_t first,uint32_t rows,uint32_t cols,float *out) {
    assert(!first && rows==4096 && cols==4096);
    std::fill_n(out,rows*cols,3.0f);
    return 0;
}
int main() {
    k2rt_stage_api_v1 api{};
    k2rt_request version{2,0,0,0,sizeof api};
    uint32_t written=1;
    assert(k2rt_stage_get_api(&version,&api,&written)==K2RT_VERSION && !written);
    version.major=1;
    assert(!k2rt_stage_get_api(&version,&api,&written) && written==sizeof api && api.run);
    std::array<float,4096> y{};
    k2rt_stage_receipt_v1 receipt{};
    k2rt_stage_request_v1 req{};
    req.rank=2;
    req.graph={{0,0,0,0,4096,fill,nullptr,nullptr,nullptr},4096,1,2,1,{1,2},-0.5f,17.f};
    auto reject=[&](const k2rt_stage_request_v1 &q,int expected=K2RT_UNSUPPORTED) {
        y.fill(91.f);
        receipt.state.generation=77;
        assert(api.run(&q,y.data(),sizeof y,&receipt)==expected);
        assert(std::all_of(y.begin(),y.end(),[](float v){return v==91.f;}));
        assert(receipt.state.generation==77);
    };
    auto q=req;
    q.rank=3; reject(q);
    q=req; q.graph.axis=0; reject(q);
    q=req; q.transport=K2RT_CARD_P2P; reject(q);
    q=req; q.graph.ops[1]=1; reject(q);
    q=req; q.graph.columns=2048; reject(q);
    q=req; q.graph.scale=std::numeric_limits<float>::quiet_NaN(); reject(q);
    q=req; q.graph.input.rows=4095; reject(q,K2RT_INVALID);
    q=req; q.graph.input.ordinal=1; reject(q,K2RT_INVALID);
    q=req; q.mode=K2RT_STAGE_PIPE; reject(q);
    q=req; q.sample_count=4; reject(q,K2RT_INVALID);
    q=req; q.gate=[](void*, const k2rt_stage_state_v1*)->int{return K2RT_BUSY;};
    reject(q,K2RT_BUSY);
    assert(!api.run(&req,y.data(),sizeof y,&receipt));
    assert(receipt.state.mode==K2RT_STAGE_LOCAL && receipt.state.owners[0].launches==2 &&
           !receipt.state.owners[1].allocations && !receipt.state.owners[1].launches);
    assert(std::all_of(y.begin(),y.end(),[](float v){return v==17.f-6144.f;}));
    std::puts("PASS ABI negotiation, rejected rank/shape/operator/axis/PD/P2P, cancellation, single-tile AUTO");
}
