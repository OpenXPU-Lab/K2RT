/* SPDX-License-Identifier: Apache-2.0 */
#include <cassert>
#include <fstream>
#include <filesystem>
#include <limits>
#include <vector>
#include "attention-config.h"

int host_core=0,host_cluster=0;
extern void kunlun_attention_matmul(unsigned char *,const unsigned char *,const unsigned char *,const KunlunAttentionConfig *);
extern void kunlun_attention_softmax_fast(unsigned char *,const unsigned char *,const unsigned char *,const KunlunAttentionConfig *);
namespace fs=std::filesystem;
using Bytes=std::vector<unsigned char>;
static Bytes read(const fs::path &path) {
    std::ifstream stream(path,std::ios::binary);
    assert(stream.good());
    return Bytes(std::istreambuf_iterator<char>(stream),{});
}
static void save(const fs::path &path,const Bytes &bytes) {
    std::ofstream stream(path,std::ios::binary);
    assert(stream.good());
    stream.write(reinterpret_cast<const char *>(bytes.data()),bytes.size());
    assert(stream.good());
}
static KunlunAttentionConfig cfg(const fs::path &name) {
    auto raw=read(name);
    KunlunAttentionConfig value;
    assert(raw.size()>=sizeof(value));
    __builtin_memcpy(&value,raw.data(),sizeof(value));
    return value;
}
template<class Fn> static void grid(Fn fn) {
    for(host_cluster=0;host_cluster<4;++host_cluster)
        for(host_core=0;host_core<16;++host_core)
            fn();
}
int main(int argc,char **argv) {
    assert(argc==3);
    const fs::path root=argv[1],out=argv[2];
    const auto q=read(root/"q.bin"),k=read(root/"k.bin"),v=read(root/"v.bin");
    const auto qk=cfg(root/"qkcfg.bin"),sm=cfg(root/"smcfg.bin"),pv=cfg(root/"pvcfg.bin");
    assert(q.size()==8*16*256*4 && k.size()==2*32*256*4 && v.size()==k.size());
    for(int arm=0;arm<2;++arm) {
        Bytes scores(16*8*32*4,0xff), probs(scores.size(),0xff),y(q.size(),0xff);
        auto mask=read(root/("mask"+std::to_string(arm)+".bin"));
        assert(mask.size()==8*32*4);
        grid([&]{kunlun_attention_matmul(scores.data(),k.data(),q.data(),&qk);});
        grid([&]{kunlun_attention_softmax_fast(probs.data(),scores.data(),mask.data(),&sm);});
        grid([&]{kunlun_attention_matmul(y.data(),v.data(),probs.data(),&pv);});
        save(out/("scores"+std::to_string(arm)+".bin"),scores);
        save(out/("prob"+std::to_string(arm)+".bin"),probs);
        save(out/("y"+std::to_string(arm)+".bin"),y);
    }
}
