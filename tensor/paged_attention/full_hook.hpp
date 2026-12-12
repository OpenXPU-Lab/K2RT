#pragma once
#include "bridge.hpp"
#include "full.h"
#include <fstream>

// Integrated into the checked CPU graph after native and CPU PV agreement.
// Keep the original graph values until the entire submitted layer passes.
namespace bonsai {
struct Hook {
    using Bytes=k2rt::paged_q8::Bytes;
    std::ofstream log;
    bool opened=false;
    std::unique_ptr<k2rt::paged_q8::Bridge<Hook>> bridge;
    void init() {
        bridge=std::make_unique<k2rt::paged_q8::Bridge<Hook>>(*this,
            std::vector<std::vector<uint32_t>>(16,{1,0,2}),8);
        log.exceptions(std::ios::badbit|std::ios::failbit);
        log.open("layers.bin",std::ios::binary);
        k2rt::kv::require(!pa_full_open(1),"PA open");
        opened=true;
    }
    size_t capacity(size_t layer) const {return layer<16?55360:0;}
    bool write(size_t l,size_t off,const uint8_t *p,size_t n) {
        if(pa_full_write(l,off,p,n)) return false;
        log.write((const char*)p,n);
        return true;
    }
    std::vector<float> submit(size_t layer,const Bytes &req,size_t words) {
        std::vector<float> actual(words);
        log.write((const char*)req.data(),req.size());
        k2rt::kv::require(!pa_full_run(layer,req.data(),req.size(),actual.data(),words),"PA submit");
        log.write((const char*)actual.data(),words*4);
        log.flush();
        return actual;
    }
    template<class Tensor,class Pack>
    void apply(const k2rt::kv::Table &t,size_t pos,size_t n,size_t l,Tensor *q,Tensor *out,Pack pack) {
        k2rt::kv::require(opened && out && out->data && (n==1 || n==8),"PA graph");
        uint32_t desc[]={uint32_t(l),uint32_t(pos),uint32_t(n),uint32_t(t.used)};
        log.write((const char*)desc,sizeof(desc));
        log.write((const char*)out->data,n*24576);
        bridge->apply(t,pos,n,l,q,out,pack);
    }
    void finish() {
        log.close();
        opened=false;
        k2rt::kv::require(!pa_full_close(0),"PA close");
        k2rt::kv::require(bridge->words==2949120,"PA coverage");
    }
    ~Hook(){if(opened)pa_full_close(1);}
};
}
