#pragma once
#include "../../../runtime/kv_cache/paged.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstring>
#include <string>

namespace bonsai {
using k2rt::kv::require;
struct Bridge {
    static constexpr size_t width=256, heads=24, kv_heads=4, page_size=256;
    static constexpr size_t head_bytes=width/32*34, row_bytes=head_bytes*kv_heads;
    std::vector<k2rt::kv::Table> cache;
    size_t start=0, count=0, layer=0;
    uint64_t pairs=0, words=0;
    float max_error=0;
    std::string failure;
    explicit Bridge(size_t capacity) : cache(16,{page_size,row_bytes,capacity}) {}

    void begin(size_t pos, size_t n) {
        require(failure.empty(),"poisoned graph");
        start=pos; count=n; layer=0;
    }
    void end() {
        require(failure.empty(),failure.c_str());
        require(layer==cache.size(),"missing attention layers");
    }
    void truncate(size_t n) { for (auto &t:cache) t.truncate(n); }
    static bool eval(ggml_tensor *op, bool ask, void *user) {
        if (ask) return op->op==GGML_OP_FLASH_ATTN_EXT;
        auto &self=*static_cast<Bridge*>(user);
        try { self.execute(op); return true; }
        catch (const std::exception &e) { self.failure=e.what(); return false; }
    }
    void execute(ggml_tensor *op) {
        auto q=op->src[0], k=op->src[1], v=op->src[2], mask=op->src[3];
        require(layer<cache.size() && !op->src[4],"unexpected layer or sink");
        for (auto *t:{q,k,v,mask,op})
            require(t && t->data && t->buffer && ggml_backend_buffer_is_host(t->buffer) &&
                    t->ne[3]==1,"expected CPU tensors, one sequence");
        require(q->type==GGML_TYPE_F32 && q->ne[0]==width && q->ne[1]==int64_t(count) &&
                q->ne[2]==heads && q->nb[0]==4 && op->type==GGML_TYPE_F32 &&
                op->ne[0]==width && op->ne[1]==heads && op->ne[2]==int64_t(count) &&
                ggml_is_contiguous(op),"Q/output layout");
        for (auto *t:{k,v}) require(t->type==GGML_TYPE_Q8_0 && t->ne[0]==width &&
                t->ne[2]==kv_heads && t->ne[1]>=int64_t(start+count) &&
                t->nb[0]==34 && t->nb[1]==row_bytes && t->nb[2]==head_bytes,"Q8 KV layout");
        require(mask->type==GGML_TYPE_F16 && mask->ne[0]==k->ne[1] &&
                mask->ne[1]>=int64_t(count) && mask->ne[2]==1 && mask->nb[0]==2,"mask layout");
        for (size_t i=0;i<count;++i) {
            auto row=reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(mask->data)+i*mask->nb[1]);
            for (size_t j=0;j<size_t(mask->ne[0]);++j)
                require(row[j]==(j<=start+i ? 0 : 0xfc00),"noncausal or skipped history");
        }
        float params[3];
        std::memcpy(params,op->op_params,sizeof(params));
        require(params[0]==0.0625f && params[1]==0 && params[2]==0,"unexpected attention scale");
        auto &table=cache[layer++];
        std::vector<k2rt::kv::Page> spans;
        for (size_t p=start/page_size; p<=(start+count-1)/page_size; ++p) {
            auto span=[p](ggml_tensor *t){
                size_t offset=p*page_size*row_bytes;
                require(offset<ggml_nbytes(t),"page start");
                return k2rt::kv::Span{static_cast<const uint8_t*>(t->data)+offset,
                    std::min(page_size*row_bytes,ggml_nbytes(t)-offset),row_bytes};
            };
            spans.push_back({span(k),span(v)});
        }
        table.append(start,count,spans);
        auto traits=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        auto convert=ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
        require(traits && traits->vec_dot_type==GGML_TYPE_Q8_0 && traits->vec_dot &&
                traits->from_float && convert,"missing Q8 CPU kernels");
        for (size_t i=0;i<count;++i) for (size_t h=0;h<heads;++h) {
            const size_t offset=h/(heads/kv_heads)*head_bytes;
            alignas(64) uint8_t packed[head_bytes];
            auto x=static_cast<const uint8_t*>(q->data)+q->nb[1]*i+q->nb[2]*h;
            traits->from_float(reinterpret_cast<const float*>(x),packed,width);
            auto dot=[&](const uint8_t *key){
                float score;
                traits->vec_dot(width,&score,0,key+offset,0,packed,0,1);
                return score;
            };
            auto unpack=[&](const uint8_t *val,float *f){convert(val+offset,f,width);};
            alignas(64) float result[width];
            k2rt::kv::attention<width>(table,start+i+1,params[0],dot,unpack,result);
            float *dest=static_cast<float*>(op->data)+(i*heads+h)*width;
            for (size_t d=0;d<width;++d) {
                float delta=std::abs(dest[d]-result[d]);
                require(delta<=0.0005f*(1+std::abs(dest[d])) && std::isfinite(dest[d]),
                        "paged attention differs from native Q8 oracle");
                max_error=std::max(max_error,delta);
            }
            std::memcpy(dest,result,sizeof(result));
            pairs+=start+i+1;
            words+=width;
        }
    }
};
} // namespace bonsai
