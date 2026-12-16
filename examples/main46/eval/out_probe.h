// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace gdn46 {
// Optional single-request diagnostic. Callback supplies existing Native17
// views and includes the bytes returned here in the physical receipt.
template<class Get,class Pull>
uint64_t out_probe(unsigned layer, unsigned rows, Get&& get, Pull&& pull) {
    const char* dir=std::getenv("K2RT46_GDN_OUT_PROBE");
    if (!dir || !*dir || rows!=1 || (layer!=8 && layer!=17)) return 0;
    const std::filesystem::path root(dir);
    if (!std::filesystem::exists(root/"arm")) return 0;
    const auto target=root/(layer==8 ? "l08" : "l17");
    if (!std::filesystem::create_directory(target)) return 0; // first successful row only
    uint64_t total=0;
    for (const char* k : {"qkvz","ba","raw","packet","core","mid",
                          "code1","q1","gain1","p1","bq","baux","bp"}) {
        const auto v=get(k);
        if (!v.id) continue;
        if (v.bytes==0 || v.bytes>2*1024*1024) throw std::runtime_error("GDN probe bound");
        std::vector<uint8_t> bytes(v.bytes);
        pull(v,bytes.data());
        total+=v.bytes;
        const auto f=(target/(std::string(k)+".bin")).string();
        FILE* out=std::fopen(f.c_str(),"wb");
        if (!out) throw std::runtime_error("GDN probe write open");
        const auto n=std::fwrite(bytes.data(),1,bytes.size(),out);
        const auto rc=std::fclose(out);
        if (n!=bytes.size() || rc) throw std::runtime_error("GDN probe write");
    }
    return total;
}
}
