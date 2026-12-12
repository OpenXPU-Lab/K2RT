#pragma once
#include "../../../runtime/kv_cache/resident.hpp"
namespace bonsai {
struct Hook {
    k2rt::kv::Resident card;
    uint64_t words=0;
    float max_err=0;
    void init(const std::string &dir) { card.open(dir+"/resident.json"); }
    void apply(const k2rt::kv::Table &table,size_t start,size_t count,size_t,
               ggml_tensor *q,ggml_tensor *out,ggml_from_float_t pack) {
        k2rt::kv::require(table.used==start+count && count<=21,"tensor hook extent");
        std::vector<uint8_t> queries(count*6*272);
        for(size_t g=0;g<4;++g) {
            for(size_t i=0;i<count;++i) for(size_t h=0;h<6;++h) {
                auto x=static_cast<const uint8_t*>(q->data)+q->nb[1]*i+q->nb[2]*(g*6+h);
                pack(reinterpret_cast<const float*>(x),queries.data()+(i*6+h)*272,256);
            }
            auto y=card.attend(table,start,count,6,g,queries);
            auto dst=static_cast<float*>(out->data);
            for(size_t i=0;i<count;++i) for(size_t j=0;j<6*256;++j) {
                float &native=dst[(i*4+g)*6*256+j], actual=y[i*6*256+j];
                float delta=std::abs(native-actual);
                k2rt::kv::require(std::isfinite(native) && delta<=0.0005f*(1+std::abs(native)),
                                 "device attention exceeds per-element bound");
                max_err=std::max(max_err,delta);
                native=actual;
                ++words;
            }
        }
    }
    void finish() {
        card.finish();
        std::fprintf(stderr,"K2_TENSOR_WORDS=%llu max_abs=%.9g\n",
                static_cast<unsigned long long>(words),max_err);
    }
};
}
