#include "k2rt_redistribute.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc,char **argv) {
    // A full-card diagnostic. Operates only when the explicit argument is present.
    if(argc!=2 || std::strcmp(argv[1],"verify"))return 2;
    k2rt_tensor_api_v1 a{};k2rt_redistribute_api_v1 transport{};
    uint32_t written=0;k2rt_request r{1,0,0,0,sizeof a};
    assert(!k2rt_tensor_get_api(&r,&a,&written) && written==sizeof a);
    r.table_capacity=sizeof transport;
    assert(!k2rt_redistribute_get_api(&r,&transport,&written) && written==sizeof transport);
    k2rt_tensor_context *ctx=nullptr;
    assert(!a.open(0,nullptr,&ctx));
    constexpr uint64_t rows=1025,cols=2048,bytes=rows*cols*4;
    k2rt_tensor x=0;
    assert(!a.alloc(ctx,rows,cols,K2RT_TENSOR_PD1,&x));
    k2rt_tensor probe=6789;k2rt_move_receipt_v1 untouched{};
    untouched.wall_ns=981;
    assert(transport.move(ctx,x,K2RT_TENSOR_ROWS,&probe,&untouched)==K2RT_INVALID);
    assert(probe==6789 && untouched.wall_ns==981);
    std::vector<float> data(rows*cols),result(rows*cols);
    for(uint64_t j=0;j<data.size();++j)data[j]=float(int((j*107+j/53)%1979)-984);
    assert(!a.upload(ctx,x,data.data(),bytes));
    auto move=[&](k2rt_tensor original,uint32_t placement,const char *label) {
        k2rt_tensor new_tensor=0;
        k2rt_tensor_info_v1 src{},dst{};
        assert(!a.info(ctx,original,&src));
        k2rt_tensor_stats_v1 before{},after{};
        assert(!a.stats(ctx,&before));
        k2rt_move_receipt_v1 t{};
        assert(!transport.move(ctx,original,placement,&new_tensor,&t));
        assert(!a.stats(ctx,&after) && !a.info(ctx,new_tensor,&dst));
        assert(dst.initialized && src.storage!=dst.storage && src.cols==dst.cols && src.rows==dst.rows);
        for(unsigned p=0;p<2;++p) {
            assert(after.pd[p].h2d_bytes-before.pd[p].h2d_bytes==t.staged[1-p]);
            assert(after.pd[p].d2h_bytes-before.pd[p].d2h_bytes==t.staged[p]);
            uint64_t own=0;
            for(uint64_t i=dst.row0[p];i<dst.row0[p]+dst.local_rows[p];++i)
                if(i>=src.row0[p] && i<src.row0[p]+src.local_rows[p])own+=cols*4;
            assert(t.local_d2d[p]==own && t.staged[1-p]==dst.local_rows[p]*cols*4-own);
        }
        assert(!a.download(ctx,new_tensor,result.data(),bytes) && result==data);
        std::printf("{\"move\":\"%s\",\"bytes\":%lu,\"local\":[%lu,%lu],\"staged_from\":[%lu,%lu],"
                    "\"chunks\":[%lu,%lu],\"d2h_ns\":[%lu,%lu],\"h2d_ns\":[%lu,%lu],"
                    "\"host_memcpy_ns\":%lu,\"wall_ns\":%lu}\n",
                    label,bytes,t.local_d2d[0],t.local_d2d[1],t.staged[0],t.staged[1],
                    t.stage_chunks[0],t.stage_chunks[1],t.d2h_ns[0],t.d2h_ns[1],
                    t.h2d_ns[0],t.h2d_ns[1],t.host_memcpy_ns,t.wall_ns);
        return new_tensor;
    };
    auto other=move(x,K2RT_TENSOR_PD0,"pd1_to_pd0");
    auto copy=move(other,K2RT_TENSOR_REPLICATE,"broadcast_pd0");
    auto split=move(copy,K2RT_TENSOR_ROWS,"replicated_to_rows");
    auto gathered=move(split,K2RT_TENSOR_REPLICATE,"allgather");
    auto full=move(gathered,K2RT_TENSOR_PD1,"select_pd1");
    for(auto id:{x,other,copy,split,gathered,full})assert(!a.release(ctx,&id) && !id);
    k2rt_tensor_stats_v1 ending{};assert(!a.stats(ctx,&ending));
    assert(!ending.handles && !ending.storages && !ending.failed);
    for(auto &p:ending.pd)assert(p.free_bytes==p.capacity && p.free_bytes==p.largest_free);
    assert(!a.close(&ctx) && !ctx);
}
