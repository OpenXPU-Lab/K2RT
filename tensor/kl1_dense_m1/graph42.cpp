// SPDX-License-Identifier: Apache-2.0
#include "graph42.h"
#include "dense41.h"
#include <cstring>
namespace {
constexpr k2rt42_storage_v1 spec(const char *name,const char *type,const char *layout,
                                 uint64_t rows,uint64_t cols,uint64_t stride,uint32_t access) {
    return {name,type,layout,{rows,cols},{cols*stride,stride},rows*cols*stride,access};
}
constexpr k2rt42_projection_v1 registry[] = {
#include "projections.inc"
};
bool eq(const char *a,const char *b) { return a && b && !std::strcmp(a,b); }
}
extern "C" const k2rt42_projection_v1 *k2rt42_find_projection_v1(
        uint32_t k,uint32_t n,const char *type,const char *layout) {
    for (const auto &p:registry)
        if (p.k==k && p.n==n && eq(p.storage[0].dtype,type) && eq(p.storage[0].layout,layout)) return &p;
    return nullptr;
}
extern "C" int32_t k2rt42_run_projection_v1(void *binding,const k2rt42_projection_v1 *p,
        const k2rt41_view_v1 *views,uint32_t count,k2rt41_stats_v1 *stats) {
    if (!stats || stats->size!=sizeof(*stats)) return K2RT41_INVALID;
    *stats={};
    stats->size=sizeof(*stats);
    if (!p) return K2RT41_UNSUPPORTED;
    if (count!=3 || !views) return K2RT41_INVALID;
    for (const auto &entry:registry) if (p==&entry) {
        // Check against the selected node, even when two shapes use one image.
        for (unsigned i=0;i<3;++i) {
            const auto &s=p->storage[i];
            const auto &v=views[i];
            if (v.size!=sizeof(v) || v.rank!=2 || !v.dims || !v.byte_strides ||
                v.dims[0]!=s.dims[0] || v.dims[1]!=s.dims[1] ||
                v.byte_strides[0]!=s.strides[0] || v.byte_strides[1]!=s.strides[1] ||
                v.bytes!=s.bytes || v.access!=s.access || !eq(v.name,s.name) ||
                !eq(v.dtype,s.dtype) || !eq(v.layout,s.layout)) return K2RT41_INVALID;
        }
        k2rt41_request_v1 r{sizeof(r),3,"dense.m1",p->implementation,p->numeric_contract,
                            p->manifest_sha256,views,nullptr,0};
        return p->op(binding,&r,stats);
    }
    return K2RT41_INVALID;
}
