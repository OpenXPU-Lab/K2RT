/* SPDX-License-Identifier: Apache-2.0 */
#include "native_weight.h"

#include "main43/native/src/wsd43.h"
#include "main45/operators/dense/out46/pack.h"
#include "main45/operators/dense/w13ew/pack.h"
#include "main45/operators/dense/w8k32/pack.h"
#include "main46/operators/iq4/pack.h"
#include "main46/operators/w5/pack.h"
#include "main46/operators/q5_lane8/pack.h"
#include "main46/operators/w13_radix4/pack.h"
#include "main46/operators/w13_radix4/normal.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace {

// This original MAIN45 loader has no provider dependency. Keep its one
// implementation in the existing pack.inc, with its upstream MIT notice.
struct Q6KInfo { int k, n; std::size_t scale_offset, payload_bytes; };
void require(bool ok) {
    if (!ok) throw std::invalid_argument("invalid Q6_K weight bytes");
}
#include "main45/native/pack.inc"

using namespace k2rt::kl1;
constexpr std::size_t io_alignment=256;

bool live(Bytes view) noexcept {
    const auto start=reinterpret_cast<std::uintptr_t>(view.data);
    return start && view.size && view.size<=UINTPTR_MAX-start;
}

bool overlaps(Bytes a, Bytes b) noexcept {
    const auto x=reinterpret_cast<std::uintptr_t>(a.data);
    const auto y=reinterpret_cast<std::uintptr_t>(b.data);
    return x<y ? y-x<a.size : x-y<b.size;
}

bool gdn_shapes(WeightKey key) noexcept {
    return (key.k==2048 && key.n==12288) || (key.k==4096 && key.n==2048);
}

bool q5_factors(Bytes source, unsigned limit) noexcept {
    for (std::size_t offset=0;offset<source.size;offset+=176) {
        for (unsigned i=0;i<4;i+=2) {
            const unsigned half=source.data[offset+i] | (unsigned(source.data[offset+i+1])<<8);
            if ((half&0x7fff)>limit) return false;
        }
    }
    return true;
}

void plane(NativeWeight &description,PlaneKind kind,std::size_t bytes) noexcept {
    description.planes[description.plane_count++]={kind,description.packed_bytes,bytes};
    description.packed_bytes+=bytes;
}

bool little_endian() noexcept {
    const std::uint32_t one=1;
    return *reinterpret_cast<const unsigned char *>(&one)==1;
}

} // namespace

namespace k2rt::kl1 {

WeightStatus describe(WeightKey key,NativeWeight &out) noexcept {
    if (!little_endian()) return WeightStatus::unsupported_shape;
    NativeWeight value{};
    value.key=key;
    value.physical_n=key.n;
    value.source_count=1;
    value.alignment=io_alignment;

    switch (key.layout) {
    case WeightLayout::q4_k_out_w8:
    case WeightLayout::q5_k_w8: {
        const bool out4=key.layout==WeightLayout::q4_k_out_w8;
        if (out4 && key.k!=4096) return WeightStatus::unsupported_shape;
        if (!gdn_shapes(key)) return WeightStatus::unsupported_shape;
        const auto weights=std::size_t(key.k)*key.n;
        value.source_bytes[0]=weights/256*(out4?144:176);
        value.activation=ActivationContract::f32_to_q8_k_k32;
        value.reversible=true;
        plane(value,PlaneKind::weight,weights);
        plane(value,PlaneKind::header,weights/256*16);
        break;
    }
    case WeightLayout::q5_k_w13_normal10:
    case WeightLayout::q5_k_lane8_w8: {
        const bool lane=key.layout==WeightLayout::q5_k_lane8_w8;
        if (!gdn_shapes(key) || (lane && key.k!=2048)) return WeightStatus::unsupported_shape;
        const auto weights=std::size_t(key.k)*key.n;
        const auto blocks=weights/256;
        value.source_bytes[0]=blocks*176;
        value.reversible=!lane;
        if (lane) {
            value.activation=ActivationContract::f32_q5_k_lane8_q8_k;
            plane(value,PlaneKind::weight_low,weights);
            plane(value,PlaneKind::weight_high,weights);
            plane(value,PlaneKind::header,blocks*16);
        } else {
            value.activation=ActivationContract::f32_q5_k_w13_normal10;
            plane(value,PlaneKind::weight,weights);
            plane(value,PlaneKind::scale,blocks*16);
            plane(value,PlaneKind::minimum,blocks*16);
            plane(value,PlaneKind::factor,blocks*2);
            plane(value,PlaneKind::minimum_factor,blocks*2);
        }
        break;
    }
    case WeightLayout::iq4_xs_w8: {
        iq46_iq4_layout iq{};
        if (iq46_iq4_requirements(key.k,key.n,&iq)) return WeightStatus::unsupported_shape;
        value.source_bytes[0]=iq.raw_bytes;
        value.activation=ActivationContract::q8_k_k32;
        value.reversible=true;
        plane(value,PlaneKind::weight,iq.weight_bytes);
        plane(value,PlaneKind::scale,iq.scale_bytes);
        plane(value,PlaneKind::factor,iq.factor_bytes);
        if (value.planes[0].offset!=iq.weight_offset || value.planes[1].offset!=iq.scale_offset ||
            value.planes[2].offset!=iq.factor_offset || value.packed_bytes!=iq.packed_bytes)
            return WeightStatus::unsupported_shape;
        break;
    }
    case WeightLayout::q4_k_w13_ew: {
        if (key.k!=K2RT44_W13EW_K || key.n!=K2RT44_W13EW_N) return WeightStatus::unsupported_shape;
        const auto weights=std::size_t(key.k)*key.n;
        value.source_bytes[0]=K2RT44_W13EW_RAW_BYTES;
        value.activation=ActivationContract::q8_k_w13_ew;
        plane(value,PlaneKind::weight,K2RT44_W13EW_LOW_BYTES);
        plane(value,PlaneKind::scale,weights/32*2);
        plane(value,PlaneKind::minimum,weights/32*2);
        plane(value,PlaneKind::factor,weights/256*2);
        plane(value,PlaneKind::minimum_factor,weights/256*2);
        break;
    }
    case WeightLayout::q8_0_w8_k32: {
        if ((key.k!=256 && key.k!=512 && key.k!=2048 && key.k!=8192) || !key.n || key.n>8192)
            return WeightStatus::unsupported_shape;
        value.physical_n=(key.n+31u)&~31u;
        const auto weights=std::size_t(key.k)*value.physical_n;
        value.source_bytes[0]=std::size_t(key.k/32)*key.n*34;
        value.activation=ActivationContract::q8_0_stream_f16_as;
        plane(value,PlaneKind::weight,weights);
        plane(value,PlaneKind::scale,weights/16);
        break;
    }
    case WeightLayout::q6_k_w8_k16: {
        const bool out_shape=key.k==K2RT44_Q6_OUT_K && key.n==K2RT44_Q6_OUT_N;
        const bool head_shape=key.k==2048 && (key.n==32000 || key.n==124160 || key.n==248320);
        if (!out_shape && !head_shape) return WeightStatus::unsupported_shape;
        const auto weights=std::size_t(key.k)*key.n;
        value.source_bytes[0]=weights/256*210;
        value.activation=ActivationContract::f32_community_a8_k256;
        plane(value,PlaneKind::weight,weights);
        plane(value,PlaneKind::scale,weights/4);
        break;
    }
    case WeightLayout::iq3_s_wsd_gate_up:
    case WeightLayout::iq3_s_wsd_down: {
        namespace wsd=main41::wsd43;
        const bool gu=key.layout==WeightLayout::iq3_s_wsd_gate_up;
        if (gu ? key.k!=2048 || key.n!=1024 : key.k!=512 || key.n!=2048)
            return WeightStatus::unsupported_shape;
        value.source_count=gu?2u:1u;
        value.source_bytes={wsd::raw_bytes,gu?wsd::raw_bytes:0};
        value.activation=ActivationContract::iq3_s_q8_k;
        plane(value,PlaneKind::weight,gu?wsd::gu_w:wsd::down_w);
        plane(value,PlaneKind::scale,gu?wsd::gu_s:wsd::down_s);
        plane(value,PlaneKind::factor,gu?wsd::gu_d:wsd::down_d);
        break;
    }
    default:
        return WeightStatus::unsupported_shape;
    }

    for (std::size_t i=0;i<value.plane_count;++i) {
        if (value.planes[i].offset % io_alignment) return WeightStatus::unsupported_shape;
    }
    out=value;
    return WeightStatus::ok;
}

WeightStatus raw_shard(WeightKey key,std::uint32_t source_rows,std::uint32_t first_row,
                       Bytes whole,Bytes &out) noexcept {
    NativeWeight d{};
    const auto status=describe(key,d);
    if (status!=WeightStatus::ok) return status;
    const bool full_source=key.layout==WeightLayout::iq3_s_wsd_down ||
        key.layout==WeightLayout::q5_k_w13_normal10 || key.layout==WeightLayout::q5_k_lane8_w8;
    if (d.source_count!=1 || (full_source && (first_row || source_rows!=key.n)))
        return WeightStatus::unsupported_shape;
    if (!live(whole) || first_row>source_rows || key.n>source_rows-first_row)
        return WeightStatus::invalid_span;
    const auto row_bytes=d.source_bytes[0]/key.n;
    if (source_rows>std::numeric_limits<std::size_t>::max()/row_bytes || whole.size!=source_rows*row_bytes)
        return WeightStatus::invalid_span;
    out={whole.data+first_row*row_bytes,d.source_bytes[0]};
    return WeightStatus::ok;
}

WeightStatus pack_owned(WeightKey key, Bytes src0, Bytes src1, std::vector<std::uint8_t> &dst) noexcept {
    NativeWeight d{};
    auto status=describe(key,d);
    if (status!=WeightStatus::ok) return status;
    const Bytes old{dst.data(),dst.size()};
    if (!live(src0) || src0.size!=d.source_bytes[0] ||
        (d.source_count==1 ? src1.data || src1.size : !live(src1) || src1.size!=d.source_bytes[1]) ||
        (old.size && (overlaps(old,src0) || (src1.size && overlaps(old,src1)))))
        return WeightStatus::invalid_span;
    try {
        if (key.layout==WeightLayout::q6_k_w8_k16 && key.k==2048) {
            auto staged=q6_pack(src0.data,src0.size,
                {static_cast<int>(key.k),static_cast<int>(key.n),d.planes[1].offset,d.packed_bytes});
            dst.swap(staged);
            return WeightStatus::ok;
        }
        std::vector<std::uint8_t> staged(d.packed_bytes);
        status=pack(key,src0,src1,{staged.data(),staged.size()});
        if (status==WeightStatus::ok) dst.swap(staged);
        return status;
    } catch (const std::bad_alloc &) {
        return WeightStatus::no_memory;
    } catch (const std::invalid_argument &) {
        return WeightStatus::invalid_data;
    }
}

WeightStatus pack(WeightKey key,Bytes src0,Bytes src1,WritableBytes dst) noexcept {
    NativeWeight d{};
    const auto status=describe(key,d);
    if (status!=WeightStatus::ok) return status;
    const Bytes output{dst.data,dst.size};
    if (!live(src0) || src0.size!=d.source_bytes[0] || !live(output) || dst.size!=d.packed_bytes ||
        overlaps(src0,output)) return WeightStatus::invalid_span;
    if (d.source_count==1 ? src1.data || src1.size :
        !live(src1) || src1.size!=d.source_bytes[1] || overlaps(src1,output) || overlaps(src0,src1))
        return WeightStatus::invalid_span;

    auto *second=dst.data+d.planes[1].offset;
    int result=-1;
    switch (key.layout) {
    case WeightLayout::q5_k_w8:
    case WeightLayout::q4_k_out_w8:
        result=(key.layout==WeightLayout::q5_k_w8 ? k2rt46_pack_q5k_w8 : k2rt46_pack_q4k_out_w8)(key.k,key.n,src0.data,src0.size,dst.data,d.planes[0].bytes,
                                  second,d.planes[1].bytes);
        break;
    case WeightLayout::q5_k_lane8_w8:
        if (!q5_factors(src0,0x7bff)) return WeightStatus::invalid_data;
        result=lane_producer::pack(src0.data,dst.data,second,dst.data+d.planes[2].offset,key.k,key.n)?0:-1;
        break;
    case WeightLayout::q5_k_w13_normal10: {
        if (!q5_factors(src0,0x53ff)) return WeightStatus::invalid_data;
        // Integer scales are 0..63. Together with the checked factors, this
        // is the full domain of the published normal10 metadata transform.
        const auto metadata=d.packed_bytes-d.planes[1].offset;
        result=k2rt46b_pack_q5k_radix4(key.k,key.n,src0.data,src0.size,
                                     dst.data,d.planes[0].bytes,second,metadata);
        if (!result) result=k2rt46b_meta_to_normal10(key.k,key.n,second,metadata);
        break;
    }
    case WeightLayout::iq4_xs_w8:
        result=iq46_iq4_pack(key.k,key.n,src0.data,src0.size,dst.data,dst.size);
        break;
    case WeightLayout::q4_k_w13_ew:
        result=k2rt44_pack_q4k_w13_ew(src0.data,src0.size,dst.data,d.planes[0].bytes,
                                    second,K2RT44_W13EW_METADATA_BYTES);
        if (result==-2) return WeightStatus::no_memory;
        break;
    case WeightLayout::q8_0_w8_k32:
        result=k2rt44_pack_w8_k32(key.k,key.n,src0.data,src0.size,dst.data,d.planes[0].bytes,
                                 second,d.planes[1].bytes);
        break;
    case WeightLayout::q6_k_w8_k16:
        if (key.k==K2RT44_Q6_OUT_K) {
            result=k2rt44_pack_q6k_out_onchip(src0.data,src0.size,dst.data,d.planes[0].bytes,
                                            second,d.planes[1].bytes);
        } else {
            std::vector<std::uint8_t> staged;
            const auto rc=pack_owned(key,src0,src1,staged);
            if (rc!=WeightStatus::ok) return rc;
            std::memcpy(dst.data,staged.data(),staged.size());
            result=0;
        }
        break;
    case WeightLayout::iq3_s_wsd_gate_up:
        result=main41::wsd43::gate_up({src0.data,src0.size},{src1.data,src1.size},{dst.data,dst.size})?0:-1;
        break;
    case WeightLayout::iq3_s_wsd_down:
        result=main41::wsd43::down({src0.data,src0.size},{dst.data,dst.size})?0:-1;
        break;
    default:
        return WeightStatus::unsupported_shape;
    }
    return result==0 ? WeightStatus::ok : WeightStatus::invalid_data;
}

WeightStatus unpack(WeightKey key,Bytes packed,WritableBytes raw) noexcept {
    NativeWeight d{};
    const auto status=describe(key,d);
    if (status!=WeightStatus::ok) return status;
    if (!d.reversible) return WeightStatus::not_reversible;
    const Bytes output{raw.data,raw.size};
    if (!live(packed) || packed.size!=d.packed_bytes || !live(output) || raw.size!=d.source_bytes[0] ||
        overlaps(packed,output)) return WeightStatus::invalid_span;
    if (key.layout==WeightLayout::q5_k_w13_normal10) {
        try {
            std::vector<std::uint8_t> metadata(packed.data+d.planes[1].offset,packed.data+packed.size);
            if (k2rt46b_meta_from_normal10(key.k,key.n,metadata.data(),metadata.size()) ||
                k2rt46b_unpack_q5k_radix4(key.k,key.n,packed.data,d.planes[0].bytes,
                                         metadata.data(),metadata.size(),raw.data,raw.size))
                return WeightStatus::invalid_data;
            return WeightStatus::ok;
        } catch (const std::bad_alloc &) {
            return WeightStatus::no_memory;
        }
    }
    const auto result=key.layout!=WeightLayout::iq4_xs_w8 ?
        (key.layout==WeightLayout::q5_k_w8 ? k2rt46_unpack_q5k_w8 : k2rt46_unpack_q4k_out_w8)(key.k,key.n,packed.data,d.planes[0].bytes,
                             packed.data+d.planes[1].offset,d.planes[1].bytes,raw.data,raw.size) :
        iq46_iq4_restore(key.k,key.n,packed.data,packed.size,raw.data,raw.size);
    return result==0 ? WeightStatus::ok : WeightStatus::invalid_data;
}

WeightStatus verify_lane8_source(WeightKey key,Bytes source,Bytes packed) noexcept {
    if (key.layout!=WeightLayout::q5_k_lane8_w8) return WeightStatus::unsupported_shape;
    NativeWeight d{};
    const auto status=describe(key,d);
    if (status!=WeightStatus::ok) return status;
    if (!live(packed) || packed.size!=d.packed_bytes) return WeightStatus::invalid_span;
    std::vector<std::uint8_t> rebuilt;
    const auto result=pack_owned(key,source,{},rebuilt);
    if (result!=WeightStatus::ok) return result;
    return std::memcmp(packed.data,rebuilt.data(),rebuilt.size())==0 ?
        WeightStatus::ok : WeightStatus::invalid_data;
}

WeightStatus fingerprint(WeightKey key,Bytes packed,Sha256 sha256,WeightIdentity &out) noexcept {
    NativeWeight d{};
    const auto status=describe(key,d);
    if (status!=WeightStatus::ok) return status;
    if (!live(packed) || packed.size!=d.packed_bytes || !sha256) return WeightStatus::invalid_span;
    WeightIdentity value{};
    if (!sha256(packed,value.packed)) return WeightStatus::digest_error;
    for (std::size_t i=0;i<d.plane_count;++i) {
        const auto &p=d.planes[i];
        if (!sha256({packed.data+p.offset,p.bytes},value.planes[i])) return WeightStatus::digest_error;
    }
    out=value;
    return WeightStatus::ok;
}

} // namespace k2rt::kl1
