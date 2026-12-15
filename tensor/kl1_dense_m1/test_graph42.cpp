// SPDX-License-Identifier: Apache-2.0
#include "graph42.h"
#include "dense41.h"
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
static k2rt_v04_report counter{};
static uint64_t end_at,weight_offset,weight_id;
static uint32_t domain;
static const k2rt42_projection_v1 *node;
static bool held;
static int acquire(void *,const k2rt41_request_v1 *r) {
    assert(!held && r->count==3);
    const auto &w=r->views[0];
    if (w.allocation!=weight_id || w.offset!=weight_offset || w.write_id!=1 ||
        w.offset>end_at || w.bytes>end_at-w.offset) return 0;
    held=true;
    return 1;
}
static void finish(void *,const k2rt41_request_v1 *,int ok) { assert(held && ok); held=false; }
extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *,k2rt_v04_report *out) {
    *out=counter;
    return 0;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *,uint32_t pd,uint64_t kernel,
                                                const k2rt_v04_arg *args,size_t n) {
    assert(pd==domain && kernel==17 && n==5 && held);
    assert(args[0].value==weight_id && args[3].value==node->k && args[4].value==node->n);
    for (unsigned i=0;i<3;i++) assert(args[i].bytes==node->storage[i].bytes);
    return 0;
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *s,uint32_t pd,uint64_t k,
                                      const k2rt_v04_arg *a,size_t n) {
    assert(!k2rt_v04_validate_launch(s,pd,k,a,n) && !counter.pending_mask);
    ++counter.launch_attempts;
    ++counter.launches;
    counter.pending_mask=1u<<pd;
    return 0;
}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *,uint32_t pd) {
    assert(counter.pending_mask==(1u<<pd));
    counter.pending_mask=0;
    ++counter.waits;
    return 0;
}
int main(int argc,char **argv) {
    assert(argc==2);
    std::ifstream input(argv[1]);
    assert(input && !k2rt42_find_projection_v1(2048,12288,"Q5_K","ggml.block_q5_K.v1"));
    assert(!k2rt42_find_projection_v1(4096,2048,"Q6_K","ggml.block_q6_K.v1"));
    std::string dtype,layout;
    uint32_t k,n;
    uint64_t size;
    unsigned count[2]{};
    counter.pd_mask=3;
    while (input>>k>>n>>dtype>>layout>>domain>>weight_id>>weight_offset>>size>>end_at) {
        node=k2rt42_find_projection_v1(k,n,dtype.c_str(),layout.c_str());
        assert(domain<2 && node && node->storage[0].bytes==size);
        ++count[domain];
        ++weight_id;
        k2rt_dense_binding_v1 binding{sizeof(binding),domain,5,6,17,
            reinterpret_cast<k2rt_v04_session *>(&counter),node->manifest_sha256,nullptr,acquire,finish,0};
        k2rt41_view_v1 v[3]{};
        for (unsigned i=0;i<3;++i) {
            const auto &a=node->storage[i];
            v[i]={sizeof(v[i]),domain,K2RT41_HBM,a.access,5,6,i?1000+i:weight_id,1,
                  i?0:weight_offset,a.bytes,a.name,a.dtype,a.layout,2,256,a.dims,a.strides};
        }
        k2rt41_stats_v1 stats{};
        stats.size=sizeof(stats);
        auto run=[&]() { return k2rt42_run_projection_v1(&binding,node,v,3,&stats); };
        assert(run()==K2RT41_OK && stats.launches==1 && stats.waits==1 && !held);
        const auto before=counter.launch_attempts;
        const auto reject=[&]() { assert(run()==K2RT41_INVALID && !stats.launches && !held); };
        const auto layout0=v[0].layout;
        v[0].layout="wrong"; reject(); v[0].layout=layout0;
        ++v[0].write_id; reject(); --v[0].write_id;
        ++v[0].generation; reject(); --v[0].generation;
        ++v[0].allocation; reject(); --v[0].allocation;
        --v[2].bytes; reject(); ++v[2].bytes;
        v[2].allocation=weight_id; v[2].offset=weight_offset; reject();
        assert(counter.launch_attempts==before);
    }
    assert(input.eof() && count[0]==208 && count[1]==173 && counter.launch_attempts==381);
    std::cout<<"PASS 381 graph bindings, 2286 pre-submit rejections, no board access\n";
}
