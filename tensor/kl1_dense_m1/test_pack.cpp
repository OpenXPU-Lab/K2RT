// SPDX-License-Identifier: Apache-2.0
#include "dense_pack.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <vector>
using Bytes=std::vector<unsigned char>;
static Bytes read(const char *name,size_t bytes) {
    Bytes b(bytes);
    std::ifstream f(name,std::ios::binary);
    assert(f.read(reinterpret_cast<char *>(b.data()),bytes) && f.peek()==-1);
    return b;
}
int main(int argc,char **argv) {
    assert(argc==4);
    auto w=read(argv[1],512*1408),gold=read(argv[2],w.size()),x=read(argv[3],2560);
    Bytes result(w.size()),raw(2336),padded(2560);
    for (unsigned i=0;i<8;i++) std::copy_n(x.data()+320*i,292,raw.data()+292*i);
    for (unsigned i=0;i<w.size();i+=22528)
        assert(!k2rt_q5k_pack_n16(result.data()+i,22528,w.data()+i,22528));
    assert(result==gold);
    assert(!k2rt_q8k_pad320(padded.data(),2560,raw.data(),2336) && padded==x);
    assert(k2rt_q5k_pack_n16(w.data(),w.size(),w.data(),w.size()));
    assert(k2rt_q5k_pack_n16(result.data(),w.size()-1,w.data(),w.size()));
    Bytes codes(512*2048),meta(512*128),q(65536);
    assert(!k2rt_q5k_pack_mac17(codes.data(),codes.size(),meta.data(),meta.size(),w.data(),w.size()));
    assert(!k2rt_q8k_pack_mac17(q.data(),q.size(),padded.data(),padded.size(),raw.data(),raw.size()));
    assert(padded==x);
    for (unsigned i=0;i<q.size();i++) {
        unsigned lane=i/64%32,k=i/2048*64+i%64;
        assert(q[i]==(lane==k%64/16 ? raw[k/256*292+4+k%256] : 0));
    }
    for (unsigned i=0;i<codes.size();i++) {
        unsigned r=i/65536*32+i/64%32,k=i/2048%32*64+i%64;
        unsigned block=8*r+k/256,base=block*176,g=k/32%8;
        unsigned lo=(w[base+48+k%256/64*32+k%32]>>(4*(g%2)))&15;
        unsigned hi=(w[base+16+k%32]>>g)&1;
        assert(codes[i]==lo+16*hi);
        assert(meta[block*16+i%16]==w[base+i%16]);
    }
    assert(k2rt_q5k_pack_mac17(codes.data(),codes.size()-1,meta.data(),meta.size(),w.data(),w.size()));
    assert(k2rt_q5k_pack_mac17(codes.data(),codes.size(),codes.data(),meta.size(),w.data(),w.size()));
    assert(k2rt_q8k_pack_mac17(q.data(),q.size(),q.data(),2560,raw.data(),raw.size()));
    assert(k2rt_q8k_pack_mac17(q.data(),q.size()-1,padded.data(),2560,raw.data(),raw.size()));
    w[w.size()-175]=0x7c;
    assert(k2rt_q5k_pack_n16(result.data(),result.size(),w.data(),w.size()) && result==gold);
    auto saved=codes;
    assert(k2rt_q5k_pack_mac17(codes.data(),codes.size(),meta.data(),meta.size(),w.data(),w.size()) && codes==saved);
    raw.back()^=1;
    saved=q;
    assert(k2rt_q8k_pack_mac17(q.data(),q.size(),padded.data(),2560,raw.data(),raw.size()) && q==saved);
    std::puts("PASS MAC17 panels, Q5 and Q8_K layout, overlap and range rejection");
    assert(k2rt_q8k_pad320(padded.data(),2560,raw.data(),2336) && padded==x);
    std::puts("PASS streamed Q5_K 512 rows, checked Q8_K padding, malformed inputs");
}
