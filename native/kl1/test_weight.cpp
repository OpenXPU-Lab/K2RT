/* SPDX-License-Identifier: Apache-2.0 */
#include "native_weight.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using namespace k2rt::kl1;
using Buffer=std::vector<std::uint8_t>;

static Bytes bytes(const Buffer &b) { return {b.data(),b.size()}; }
static WritableBytes writable(Buffer &b) { return {b.data(),b.size()}; }
static Buffer read(const std::string &path) {
    std::ifstream input(path,std::ios::binary);
    if (!input) throw std::runtime_error("cannot read fixture");
    return Buffer(std::istreambuf_iterator<char>(input),{});
}
static bool test_digest(Bytes b,Digest &out) noexcept {
    // Check that the exact span is passed through, without requiring a
    // production SHA library in the synthetic test.
    std::uint64_t checksum=14695981039346656037ull;
    for (std::size_t i=0;i<b.size;++i) checksum=(checksum^b.data[i])*1099511628211ull;
    out={};
    for (std::size_t i=0;i<8;++i) out[i]=std::uint8_t(checksum>>(8*i));
    return true;
}
static bool refuse_digest(Bytes,Digest &) noexcept { return false; }

static void exercise(WeightKey key,Buffer src,Buffer src1={},const std::string &output={}) {
    NativeWeight layout{};
    assert(describe(key,layout)==WeightStatus::ok);
    assert(layout.source_bytes[0]==src.size() && layout.source_bytes[1]==src1.size());
    Buffer packed(layout.packed_bytes,0xa5);
    const Bytes other=src1.empty() ? Bytes{} : bytes(src1);
    assert(pack(key,{src.data(),src.size()-1},other,writable(packed))==WeightStatus::invalid_span);
    assert(pack(key,{packed.data(),src.size()},other,writable(packed))==WeightStatus::invalid_span);
    assert(std::all_of(packed.begin(),packed.end(),[](auto x){return x==0xa5;}));
    assert(pack(key,bytes(src),other,writable(packed))==WeightStatus::ok);

    Buffer owned;
    assert(pack_owned(key,bytes(src),other,owned)==WeightStatus::ok && owned==packed);
    assert(pack_owned(key,{},other,owned)==WeightStatus::invalid_span && owned==packed);
    owned.clear();
    owned.shrink_to_fit();
    WeightIdentity id{},sentinel{};
    sentinel.packed[0]=5;
    assert(fingerprint(key,bytes(packed),refuse_digest,sentinel)==WeightStatus::digest_error && sentinel.packed[0]==5);
    assert(fingerprint(key,bytes(packed),test_digest,id)==WeightStatus::ok);
    for (std::size_t i=0;i<layout.plane_count;++i) {
        const auto plane=layout.planes[i];
        Digest wanted{};
        test_digest({packed.data()+plane.offset,plane.bytes},wanted);
        assert(id.planes[i]==wanted && plane.offset%layout.alignment==0);
    }

    Bytes view{};
    if (layout.source_count==1) {
        assert(raw_shard(key,key.n,0,bytes(src),view)==WeightStatus::ok && view.data==src.data());
        assert(raw_shard(key,key.n,1,bytes(src),view)!=WeightStatus::ok);
    } else {
        assert(raw_shard(key,key.n,0,bytes(src),view)==WeightStatus::unsupported_shape);
        assert(pack(key,bytes(src),bytes(src),writable(packed))==WeightStatus::invalid_span);
    }

    Buffer restored(src.size(),0x5a);
    if (layout.reversible) {
        assert(unpack(key,bytes(packed),writable(restored))==WeightStatus::ok && restored==src);
        const auto first=packed[0];
        packed[0]=key.layout==WeightLayout::iq4_xs_w8 ? 0 : 32;
        std::fill(restored.begin(),restored.end(),0x5a);
        assert(unpack(key,bytes(packed),writable(restored))==WeightStatus::invalid_data);
        assert(std::all_of(restored.begin(),restored.end(),[](auto x){return x==0x5a;}));
        packed[0]=first;
    } else {
        assert(unpack(key,bytes(packed),writable(restored))==WeightStatus::not_reversible);
    }

    if (key.layout!=WeightLayout::q5_k_w8 && key.layout!=WeightLayout::q4_k_out_w8) {
        const std::size_t offset=key.layout==WeightLayout::q6_k_w8_k16 ? 209 : 1;
        const auto old=src[offset];
        src[offset]=0x7c;
        Buffer negative(layout.packed_bytes,0xa5);
        assert(pack(key,bytes(src),other,writable(negative))==WeightStatus::invalid_data);
        assert(std::all_of(negative.begin(),negative.end(),[](auto x){return x==0xa5;}));
        src[offset]=old;
    }

    if (!output.empty()) {
        std::ofstream stream(output,std::ios::binary);
        stream.write(reinterpret_cast<const char *>(packed.data()),packed.size());
        if (!stream) throw std::runtime_error("cannot write packed proof");
        std::cout << layout.physical_n;
        for (std::size_t i=0;i<layout.plane_count;++i)
            std::cout << ' ' << layout.planes[i].offset << ':' << layout.planes[i].bytes;
        std::cout << '\n';
    }
}

int main(int argc,char **argv) {
    if (argc>1) {
        if (argc!=6 && argc!=7) return 2;
        const auto id=static_cast<WeightLayout>(std::stoul(argv[1]));
        const auto k=static_cast<std::uint32_t>(std::stoul(argv[2]));
        const auto n=static_cast<std::uint32_t>(std::stoul(argv[3]));
        exercise({id,k,n},read(argv[4]),argc==7 ? read(argv[6]) : Buffer{},argv[5]);
        return 0;
    }
    for (const auto key : {WeightKey{WeightLayout::q5_k_w8,4096,2048},
                           {WeightLayout::q4_k_out_w8,4096,2048},
                           {WeightLayout::q6_k_w8_k16,2048,32000},
                           {WeightLayout::iq4_xs_w8,4096,2048},
                           {WeightLayout::q4_k_w13_ew,2048,12288},
                           {WeightLayout::q8_0_w8_k32,256,33},
                           {WeightLayout::q6_k_w8_k16,4096,2048},
                           {WeightLayout::iq3_s_wsd_gate_up,2048,1024},
                           {WeightLayout::iq3_s_wsd_down,512,2048}}) {
        NativeWeight d{};
        assert(describe(key,d)==WeightStatus::ok);
        exercise(key,Buffer(d.source_bytes[0]),Buffer(d.source_bytes[1]));
    }
    NativeWeight unchanged{};
    unchanged.packed_bytes=5;
    assert(describe({WeightLayout::q6_k_w8_k16,1,1},unchanged)==WeightStatus::unsupported_shape);
    assert(unchanged.packed_bytes==5);
    std::cout << "NativeWeight six formats, nine shapes, guards and inverse paths passed\n";
}
