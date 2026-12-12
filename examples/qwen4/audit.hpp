#pragma once
#include "llama.h"
#include "iq_grouped.h"
#include <cstdio>
#include <cstring>
#include <chrono>
#include <vector>

namespace iq_audit {
static bool check(ggml_tensor *y, bool ask, void *) {
    if (ask) return y->op == GGML_OP_MUL_MAT_ID;
    if (y->op != GGML_OP_MUL_MAT_ID) return true;
    const ggml_tensor *w=y->src[0], *x=y->src[1], *ids=y->src[2];
    auto reject = [&](const char *why) {
        std::fprintf(stderr,"K2IQ_FAIL name=%s reason=%s\n",y->name,why);
        return false;
    };
    for (const ggml_tensor *t: std::vector<const ggml_tensor *>{w,x,ids,y})
        if (!t || !t->data || !t->buffer || !ggml_backend_buffer_is_host(t->buffer))
            return reject("expected host buffers");
    const auto k=w->ne[0], n=w->ne[1], m=ids->ne[1];
    if (!((k==2048 && n==512) || (k==512 && n==2048)) ||
        w->ne[2]!=256 || w->ne[3]!=1 || !ggml_is_contiguous(w) ||
        ids->type!=GGML_TYPE_I32 || ids->ne[0]!=8 || m<1 || m>13 || ids->ne[2]!=1 || ids->ne[3]!=1 ||
        x->type!=GGML_TYPE_F32 || x->ne[0]!=k || (x->ne[1]!=1 && x->ne[1]!=8) ||
        x->ne[2]!=m || x->ne[3]!=1 || x->nb[0]!=4 ||
        y->type!=GGML_TYPE_F32 || y->ne[0]!=n || y->ne[1]!=8 || y->ne[2]!=m ||
        y->ne[3]!=1 || y->nb[0]!=4)
        return reject("unexpected shape, quantization or stride");
    const auto *traits = ggml_get_type_traits_cpu(w->type);
    const auto *q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    if (!traits || traits->vec_dot_type!=GGML_TYPE_Q8_K || !q8 || !q8->from_float)
        return reject("Q8_K contract");
    auto row = [](const ggml_tensor *t, int s, int token) {
        return static_cast<const char *>(t->data)+s*t->nb[1]+token*t->nb[2];
    };
    std::vector<int> groups[256];
    std::vector<int> route;
    for (int token=0; token<m; ++token) {
        bool seen[256]{};
        for (int s=0; s<8; ++s) {
            int32_t id;
            std::memcpy(&id,static_cast<const char *>(ids->data)+s*ids->nb[0]+token*ids->nb[1],4);
            if (id<0 || id>=256 || seen[id]) return reject("invalid expert ID");
            seen[id]=true;
            groups[id].push_back(8*token+s);
            route.push_back(id);
        }
    }
    const size_t packed = ggml_row_size(GGML_TYPE_Q8_K,k);
    std::vector<char> q(packed*m*x->ne[1]);
    for (int i=0; i<m*x->ne[1]; ++i)
        q8->from_float(reinterpret_cast<const float *>(row(x,i%x->ne[1],i/x->ne[1])),q.data()+packed*i,k);
    std::vector<float> result(m*8*n);
    int unique=0, shared=0;
    auto begin=std::chrono::steady_clock::now();
    for (int e=0; e<256; ++e) {
        if (groups[e].empty()) continue;
        ++unique;
        const void *inputs[13];
        float *outputs[13];
        int count=0;
        for (int i: groups[e]) {
            inputs[count] = q.data()+packed*((i/8)*x->ne[1]+i%x->ne[1]);
            outputs[count] = result.data()+i*n;
            ++count;
        }
        shared += count-count%2;
        if (k2rt_iq_group_v1(w->type,count,n,k,static_cast<const char *>(w->data)+w->nb[2]*e,
                             w->nb[2],inputs,packed,outputs,4*n)) return reject("IQ projection");
    }
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-begin).count();
    for (int i=0; i<m*8; ++i) {
        const char *gold = row(y,i%8,i/8);
        if (std::memcmp(gold,result.data()+i*n,4*n)) {
            for (int j=0; j<n; ++j) if (std::memcmp(gold+4*j,result.data()+i*n+j,4)) {
                float ref;
                std::memcpy(&ref,gold+4*j,4);
                std::fprintf(stderr,"K2IQ_DIFF %s type=%d row=%d col=%d got=%a expected=%a\n",
                             w->name,int(w->type),i,j,result[i*n+j],ref);
                break;
            }
            return reject("non-bitwise output");
        }
    }
    // Observer only. The original graph keeps its output. The routed K2RT
    // result is compared before the allocator can recycle its source rows.
    std::fprintf(stderr,"K2IQ name=%s type=%d tokens=%d words=%zu unique=%d shared=%d ns=%lld ids=",
                 w->name,int(w->type),int(m),result.size(),unique,shared,(long long)ns);
    for (size_t i=0; i<route.size(); ++i) std::fprintf(stderr,"%s%d",i?",":"",route[i]);
    std::fputc('\n',stderr);
    return true;
}
}
