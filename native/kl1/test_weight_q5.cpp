/* SPDX-License-Identifier: Apache-2.0 */
#include "native_weight.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

using namespace k2rt::kl1;
using Blob=std::vector<std::uint8_t>;

namespace {

Bytes bytes(const Blob &data) { return {data.data(),data.size()}; }
WritableBytes write(Blob &data) { return {data.data(),data.size()}; }

Blob read(const char *path,std::size_t size) {
    std::ifstream stream(path,std::ios::binary|std::ios::ate);
    if (!stream || stream.tellg()!=static_cast<std::streamoff>(size))
        throw std::runtime_error("wrong fixture size");
    Blob data(size);
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char *>(data.data()),size))
        throw std::runtime_error("fixture read failed");
    return data;
}

void unchanged(const Blob &output,std::uint8_t poison) {
    assert(std::all_of(output.begin(),output.end(),[poison](auto x) { return x==poison; }));
}

void equal_file(const Blob &actual,std::size_t at,std::size_t size,const char *path) {
    const auto expected=read(path,size);
    assert(std::memcmp(actual.data()+at,expected.data(),size)==0);
}

void synthetic(WeightKey key) {
    const bool lane=key.layout==WeightLayout::q5_k_lane8_w8;
    NativeWeight d{};
    assert(describe(key,d)==WeightStatus::ok);
    assert(d.alignment==256 && d.source_count==1 && d.physical_n==key.n);
    assert(d.activation==(lane?ActivationContract::f32_q5_k_lane8_q8_k:
                              ActivationContract::f32_q5_k_w13_normal10));
    assert(d.plane_count==(lane?3u:5u) && d.reversible!=lane);
    assert(d.planes[0].kind==(lane?PlaneKind::weight_low:PlaneKind::weight));
    assert(d.planes[1].kind==(lane?PlaneKind::weight_high:PlaneKind::scale));
    const auto blocks=std::size_t(key.n)*key.k/256;
    assert(d.source_bytes[0]==176*blocks && d.packed_bytes==(lane?528u:292u)*blocks);
    Blob raw(d.source_bytes[0]), packed(d.packed_bytes,0x5a);
    for (std::size_t i=0;i<raw.size();i+=176) {
        raw[i]=static_cast<std::uint8_t>(i/176);
        raw[i+1]=static_cast<std::uint8_t>((i%2?0x53:0x80));
        raw[i+3]=0x80; // signed zero for dmin
        for (unsigned j=16;j<176;++j) raw[i+j]=static_cast<std::uint8_t>(i+j);
    }
    Bytes selected{raw.data(),1};
    assert(raw_shard(key,key.n+1,1,bytes(raw),selected)==WeightStatus::unsupported_shape && selected.size==1);
    assert(raw_shard(key,key.n,0,bytes(raw),selected)==WeightStatus::ok && selected.size==raw.size());
    assert(pack(key,bytes(raw),{}, {raw.data(),d.packed_bytes})==WeightStatus::invalid_span);
    auto prior=raw[1];
    raw[1]=lane?0x7c:0x54;
    assert(pack(key,bytes(raw),{},write(packed))==WeightStatus::invalid_data);
    unchanged(packed,0x5a);
    raw[1]=prior;
    assert(pack(key,bytes(raw),{},write(packed))==WeightStatus::ok);
    Blob restored(raw.size(),0x55);
    if (lane) {
        assert(unpack(key,bytes(packed),write(restored))==WeightStatus::not_reversible);
        unchanged(restored,0x55);
        assert(verify_lane8_source(key,bytes(raw),bytes(packed))==WeightStatus::ok);
        raw[48]^=1; // scale zero: distinct original maps to the same device bytes
        assert(verify_lane8_source(key,bytes(raw),bytes(packed))==WeightStatus::ok);
        packed[d.planes[2].offset]^=1;
        assert(verify_lane8_source(key,bytes(raw),bytes(packed))==WeightStatus::invalid_data);
    } else {
        assert(unpack(key,bytes(packed),write(restored))==WeightStatus::ok && restored==raw);
        for (const auto offset : {std::size_t(0), d.planes[1].offset, d.planes[3].offset}) {
            auto byte=packed[offset];
            packed[offset]^=0x88;
            std::fill(restored.begin(),restored.end(),0x55);
            assert(unpack(key,bytes(packed),write(restored))==WeightStatus::invalid_data);
            unchanged(restored,0x55);
            packed[offset]=byte;
        }
    }
}

} // namespace

int main(int argc,char **argv) {
    constexpr WeightKey lane{WeightLayout::q5_k_lane8_w8,2048,12288};
    constexpr WeightKey front{WeightLayout::q5_k_w13_normal10,2048,12288};
    constexpr WeightKey back{WeightLayout::q5_k_w13_normal10,4096,2048};
    if (argc==1) {
        synthetic(lane);
        synthetic(front);
        synthetic(back);
        NativeWeight d{};
        assert(describe({lane.layout,4096,2048},d)==WeightStatus::unsupported_shape);
        std::cout << "Q5_K native synthetic contracts, no partial writes and zero-scale noninvertibility passed\n";
        return 0;
    }
    const std::string mode=argv[1];
    assert((mode=="lane" && argc==6) || ((mode=="front" || mode=="back") && argc==5));
    const auto key=mode=="lane"?lane:mode=="front"?front:back;
    NativeWeight d{};
    assert(describe(key,d)==WeightStatus::ok);
    const auto source=read(argv[2],d.source_bytes[0]);
    Blob packed;
    assert(pack_owned(key,bytes(source),{},packed)==WeightStatus::ok);
    if (mode=="lane") {
        for (unsigned i=0;i<3;++i) equal_file(packed,d.planes[i].offset,d.planes[i].bytes,argv[i+3]);
        assert(verify_lane8_source(key,bytes(source),bytes(packed))==WeightStatus::ok);
    } else {
        equal_file(packed,0,d.planes[0].bytes,argv[3]);
        equal_file(packed,d.planes[1].offset,d.packed_bytes-d.planes[1].offset,argv[4]);
        Blob restored(source.size());
        assert(unpack(key,bytes(packed),write(restored))==WeightStatus::ok && restored==source);
    }
    std::cout << mode << " exact device planes " << d.packed_bytes << " bytes\n";
}
