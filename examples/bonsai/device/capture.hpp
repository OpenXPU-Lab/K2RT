#pragma once
#include <fstream>
namespace bonsai {
struct Hook {
    std::string root;
    bool saved=false;
    void init(const std::string &dir) { root=dir; }
    void apply(const k2rt::kv::Table &table,size_t start,size_t count,size_t layer,
               ggml_tensor *q,ggml_tensor *out,ggml_from_float_t pack) {
        // First full-attention layer, second chunk of the 16-token fixture.
        if (saved || layer || start!=8 || count!=8) return;
        k2rt::kv::require(table.used==16 && table.row_bytes==4*272,"capture shape");
        auto save=[&](const char *name,const void *p,size_t bytes) {
            std::ofstream f(root+"/"+name,std::ios::binary);
            f.write(static_cast<const char*>(p),bytes);
            f.close();
            k2rt::kv::require(bool(f),"capture write");
        };
        std::vector<uint8_t> keys,values,queries(count*24*272);
        table.visit(table.used,[&](auto k,auto v) {
            keys.insert(keys.end(),k,k+4*272);
            values.insert(values.end(),v,v+4*272);
        });
        for (size_t i=0;i<count;++i) for (size_t h=0;h<24;++h) {
            auto x=static_cast<const uint8_t*>(q->data)+q->nb[1]*i+q->nb[2]*h;
            pack(reinterpret_cast<const float*>(x),queries.data()+(i*24+h)*272,256);
        }
        save("q.q8",queries.data(),queries.size());
        save("k.q8",keys.data(),keys.size());
        save("v.q8",values.data(),values.size());
        save("cpu-pv.f32",out->data,count*24*256*4);
        saved=true;
    }
    void finish() { k2rt::kv::require(saved,"no capture"); }
};
}
