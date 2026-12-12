#pragma once
#include "tensor.hpp"

namespace bonsai {
// The original graph sees the unsplit GGML chunk. Only the extra diagnostic
// provider splits query rows to fit 128 rows for six query heads per KV head.
// KV is never moved. Each borrowed prefix ends at its last subquery.
struct TiledHook : Hook {
    void apply(const k2rt::kv::Table &table,size_t start,size_t count,size_t layer,
               ggml_tensor *q,ggml_tensor *out,ggml_from_float_t pack) {
        k2rt::kv::require(count && count<=128 && start<=table.used &&
                          count==table.used-start && q && out &&
                          size_t(q->ne[1])==count && size_t(out->ne[2])==count &&
                          out->nb[2]==24*256*4,"tiled hook extent");
        for(size_t offset=0;offset<count;offset+=21) {
            const size_t rows=std::min<size_t>(21,count-offset);
            auto prefix=table;
            prefix.truncate(start+offset+rows);
            // These are temporary borrowed pointer views for Hook::apply only.
            // They are never passed back to GGML or retained in the cache.
            auto subq=*q, subout=*out;
            subq.ne[1]=rows;
            subq.data=static_cast<uint8_t*>(q->data)+offset*q->nb[1];
            subout.ne[2]=rows;
            subout.data=static_cast<uint8_t*>(out->data)+offset*out->nb[2];
            Hook::apply(prefix,start+offset,rows,layer,&subq,&subout,pack);
        }
    }
};
} // namespace bonsai
