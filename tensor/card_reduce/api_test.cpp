#include "k2rt_card_reduce.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <thread>
#include <atomic>
#include <limits>
static int other(const void *src,uint64_t row0,uint32_t rows,uint32_t cols,float *dst) {
    assert(!row0 && rows==4096 && cols==4096);
    std::fill_n(dst,rows*cols,*static_cast<const float*>(src));
    return 0;
}
static int fail(const void*,uint64_t,uint32_t,uint32_t,float*) {return K2RT_FAILED;}
int main() {
    k2rt_request q{1,0,0,0,1};
    k2rt_card_reduce_api_v1 api{};
    uint32_t n=99;
    assert(k2rt_card_reduce_get_api(&q,&api,&n)==K2RT_VERSION && !n && !api.reduce);
    q.table_capacity=sizeof api;
    assert(!k2rt_card_reduce_get_api(&q,&api,&n) && n==sizeof api && api.reduce);
    float v=3;
    k2rt_reduce_request_v1 r{0,K2RT_CARD_AUTO,0,0,4096,other,&v,nullptr,nullptr};
    std::array<float,4096> y{};
    k2rt_reduce_receipt_v1 receipt{};
    auto run=[&]{return api.reduce(&r,y.data(),sizeof y,&receipt);};
    assert(api.reduce(&r,y.data(),sizeof y-1,&receipt)==K2RT_INVALID);
    r.rows=1;
    assert(run()==K2RT_INVALID);
    r.rows=4096*129;
    assert(run()==K2RT_INVALID);
    r.rows=4096;
    r.audit_only=1;
    assert(run()==K2RT_INVALID);
    r.audit_only=0;
    r.fill=fail;
    assert(run()!=0 && !receipt.go_ns && y[0]==0);
    r.fill=other;
    assert(run()==0 && receipt.plan.count==1 && receipt.owners[0].launches==1);
    for(float a:y) assert(a==12288);
    k2rt_reduce_graph_api_v1 graph{};
    k2rt_reduce_graph_receipt_v1 gret{};
    q.table_capacity=sizeof graph;
    assert(!k2rt_reduce_graph_get_api(&q,&graph,&n) && n==sizeof graph && graph.run);
    k2rt_reduce_graph_request_v1 g{r,4096,K2RT_REDUCE_GRAPH_F32,2,1,
        {K2RT_REDUCE_GRAPH_SUM,K2RT_REDUCE_GRAPH_SCALE},0.25f,3.0f};
    auto call=[&]{return graph.run(&g,y.data(),sizeof y,&gret);};
    for(auto *field:{&g.columns,&g.dtype,&g.count,&g.axis,&g.ops[0],&g.ops[1]}) {
        auto saved=*field;
        *field=0;
        assert(call()==K2RT_UNSUPPORTED && !gret.result.go_ns && y.front()==12288);
        *field=saved;
    }
    g.bias=std::numeric_limits<float>::infinity();
    assert(call()==K2RT_UNSUPPORTED);
    g.bias=3.0f;
    assert(!call() && gret.result.owners[0].launches==2);
    for(float a:y) assert(a==3075);
    std::atomic<bool> stop{false};
    std::thread thread([&]{while(!stop.load()) std::this_thread::yield();});
    assert(call()==K2RT_BUSY && run()==K2RT_BUSY);
    stop=true;
    thread.join();
    std::puts("PASS graph rejection, different affine input, multi-thread refusal");
    std::puts("PASS ABI, invalid requests, failed callback, single-PD AUTO and independent constant input");
}
