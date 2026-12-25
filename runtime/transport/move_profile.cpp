// Calibrate the installed, explicitly host-staged redistribution operation.
// The timed interval includes destination reservation and synchronization.
#include "k2rt_redistribute.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
int main(int argc,char**argv) {
    if(argc!=2 || std::strcmp(argv[1],"staged"))return 2;
    k2rt_tensor_api_v1 tensor{};
    k2rt_redistribute_api_v1 route{};
    uint32_t written=0;k2rt_request r{1,0,0,0,sizeof tensor};
    assert(!k2rt_tensor_get_api(&r,&tensor,&written) && written==sizeof tensor);
    r.table_capacity=sizeof route;
    assert(!k2rt_redistribute_get_api(&r,&route,&written) && written==sizeof route);
    k2rt_tensor_options_v1 opts{{32ull<<20,32ull<<20},K2RT_TENSOR_AUTO,0};
    k2rt_tensor_context *c=nullptr;
    assert(!tensor.open(0,&opts,&c));
    for(uint32_t bytes:{256u,4096u,65536u,1048576u,4194304u,8388608u}) {
        k2rt_tensor src[2]{};
        std::vector<float> input[2],actual(bytes/4);
        for(unsigned pd=0;pd<2;++pd) {
            input[pd].resize(bytes/4);
            for(size_t j=0;j<input[pd].size();++j)input[pd][j]=float(int((j*491+bytes/4+349*pd)%2041)-1020);
            assert(!tensor.alloc(c,1,bytes/4,1+pd,&src[pd]));
            assert(!tensor.upload(c,src[pd],input[pd].data(),bytes));
        }
        for(unsigned rep=0;rep<7;++rep)for(unsigned j=0;j<2;++j) {
            unsigned from=j^(rep&1),to=1-from;
            k2rt_tensor dst=0;k2rt_move_receipt_v1 t{};
            assert(!route.move(c,src[from],to+1,&dst,&t));
            assert(t.staged[from]==bytes && !t.staged[to] && !t.local_d2d[0] && !t.local_d2d[1]);
            assert(t.stage_chunks[from]==(bytes+4194303)/4194304 && !t.stage_chunks[to] && t.wall_ns);
            assert(!tensor.download(c,dst,actual.data(),bytes) && actual==input[from]);
            assert(!tensor.release(c,&dst) && !dst);
            std::printf("{\"bytes\":%u,\"from\":%u,\"to\":%u,\"rep\":%u,\"chunks\":%lu,"
                        "\"d2h_ns\":%lu,\"host_ns\":%lu,\"h2d_ns\":%lu,\"wall_ns\":%lu}\n",
                        bytes,from,to,rep,t.stage_chunks[from],t.d2h_ns[from],t.host_memcpy_ns,t.h2d_ns[to],t.wall_ns);
        }
        for(auto& id:src)assert(!tensor.release(c,&id));
    }
    k2rt_tensor_stats_v1 s{};
    assert(!tensor.stats(c,&s) && !s.failed && !s.handles && !s.storages);
    for(auto& p:s.pd)assert(p.free_bytes==p.capacity && p.largest_free==p.capacity);
    assert(!tensor.close(&c) && !c);
}
