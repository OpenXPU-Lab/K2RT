// SPDX-License-Identifier: Apache-2.0
#include "dense41.h"
#include <chrono>
#include <cstring>

namespace {
static_assert(K2RT_V04_ARGS == 17, "MAIN41 native provider required");
using Clock = std::chrono::steady_clock;
struct Spec {
    const char *name, *type, *layout;
    uint64_t rows, cols, stride;
    uint32_t access;
};
constexpr Spec q6spec[] = {
    {"weight","Q6_K","ggml.block_q6_K.v1",128,8,210,K2RT41_READ},
    {"x","Q8_K","ggml.block_q8_K.v1",1,8,292,K2RT41_READ},
    {"sums","I32","row_major.v1",128,8,4,K2RT41_WRITE},
    {"y","F32","row_major.v1",1,128,4,K2RT41_WRITE}
};
bool eq(const char *a, const char *b) { return a && b && !std::strcmp(a,b); }
bool ready(const k2rt_v04_report &r, unsigned pd) {
    return (r.pd_mask & (1u<<pd)) && !r.pending_mask && !r.ambiguous_mask && !r.failed &&
        !r.closing && !r.status && !r.sdk && !r.release_status && !r.release_sdk;
}
uint64_t elapsed(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
}
enum class Format { Q5, Q6, Q8, Head, Down, State, Q4, IQ4, BF16, Mac17 };
struct Implementation { const char *name,*numeric,*manifest; };
static constexpr Implementation implementations[]={
    {"k2rt41_gdn_q5k_m1","q5k-xor88-q8k-affine-k256-f32-ordered-v1",
     "9d2af616d43dd574abb8f1fb25e3fe82530cbe7de20f82cae86c830a0263aeb6"},
    {"k2rt_dense_q6k_q8k_m1","ggml-q6k-q8k-i32-k256-f32-ordered-v1",
     "d07d7c84f0546129ced95c94f73dbf14b363d6a2b17aadea2800d8e2fa3895b3"},
    {"k2rt41_q8_0_m1","q8_0-i32-k32-f32-ordered-v1",
     "1f452bd9eff7f629907be24d410942c12c346f071ffc4ed221cfea04f9d55399"},
    {"k2rt41_q6k_head_m1","ggml-q6k-q8k-i32-k256-f32-ordered-v1",
     "921403b50920ec9ffb0a5c00dde40d905c2d6865683a8b0b4310c90371cf9815"},
    {"k2rt41_hc_down_m1","q8_0-i32-k32-f32-ordered-pad272-v1",
     "463dcda4348dfccd4702f2de485e6fca8a625ef71808183705ab1a4f0a8c5354"},
    {"k2rt41_gdn_recurrent_m1","gdn-f32-tree32-ftz-nofma-v1",
     "8c883e9383cdaeb84fe2c8275b295cc3be05aa30fb0bafd6ebc823c7926a3f22"},
    {"k2rt41_q4k_m1","ggml-q4k-q8k-affine-k256-f32-ordered-v1",
     "4deff6d45984d31be391b6c1a8b6822ff52878e21b5bd061a1b04afab5dd2ac4"},
    {"k2rt41_iq4xs_m1","ggml-iq4xs-q8k-i32-k256-f32-ordered-v1",
     "0b8ff7249f66cb600c155826f86c65c23f610456fc4923953c6e1f9163d5848f"},
    {"k2rt41_bf16_m1","ggml-bf16-bf16-f32-avx2-tree32-v1",
     "242dc3b4cb5a2d1e14d2fda76de962dddd0904807ab5b20dc28c95931c21feb8"},
    {"k2rt41_q5k_fold_m1","q5k-mac17-k16-affine-k256-f32-ordered-v1",
     "d8b10e14bd0481060db12d26f892add09a9c667bbb416e67d57c5d5ec0630d52"}
};
static int32_t execute(void *opaque, const k2rt41_request_v1 *r, k2rt41_stats_v1 *out, Format fmt, uint64_t producer=0) {
    const bool q8=fmt==Format::Q8, scalars=fmt!=Format::Q6;
    const bool head=fmt==Format::Head, down=fmt==Format::Down;
    const bool state=fmt==Format::State, mac=fmt==Format::Mac17;
    const unsigned views=mac?6u:(scalars && !state ? 3u : 4u);
    auto *b=static_cast<k2rt_dense_binding_v1 *>(opaque);
    if (!out || out->size!=sizeof(*out)) return K2RT41_INVALID;
    *out={};
    out->size=sizeof(*out);
    if (!b || b->size!=sizeof(*b) || b->retire || b->pd>1 || !b->owner || !b->generation ||
        !b->kernel || !b->native || !b->acquire || !b->finish || !r || r->size!=sizeof(*r) ||
        !r->views || r->count!=views || (mac && (!producer || producer==b->kernel)) || r->params || r->params_bytes) return K2RT41_INVALID;
    const auto &impl=implementations[static_cast<unsigned>(fmt)];
    if (!eq(r->operation,state?"gdn.step.m1":"dense.m1") || !eq(r->implementation,impl.name) ||
        !eq(r->numeric_contract,impl.numeric)) return K2RT41_UNSUPPORTED;
    const char *expected=impl.manifest;
    if (!eq(r->manifest_sha256,expected) || !eq(b->manifest_sha256,expected)) return K2RT41_INVALID;
    // Each packed Q5 weight element is a panel of sixteen GGUF blocks for the same K range.
    uint64_t n=0,k=2048;
    if (state) {
        k=128; n=32; // D and HV
    } else if (scalars) {
        const auto &y=r->views[views-1];
        if (y.size!=sizeof(y) || y.rank!=2 || !y.dims) return K2RT41_INVALID;
        n=y.dims[1];
        if (down) {
            if (n!=272) return K2RT41_UNSUPPORTED;
            n=260;
            k=8192;
        } else if (fmt==Format::BF16) {
            if (n!=64 && n!=128 && n!=512) return K2RT41_UNSUPPORTED;
        } else if (mac || fmt==Format::Q4 || fmt==Format::IQ4) {
            if (n!=512 && n!=12288) return K2RT41_UNSUPPORTED;
        } else if (head) {
            if (n!=128 && n!=4096 && n!=248320) return K2RT41_UNSUPPORTED;
        } else if (q8) {
            const auto &w=r->views[0];
            if (w.size!=sizeof(w) || w.rank!=2 || !w.dims || w.dims[1]>64) return K2RT41_INVALID;
            k=w.dims[1]*32;
            if (!((k==256 && (n==16 || n==512 || n==8192)) ||
                  (k==512 && n==2048) || (k==2048 && n==512))) return K2RT41_UNSUPPORTED;
        } else if (n!=16 && n!=512 && n!=12288) return K2RT41_UNSUPPORTED;
    }
    const Spec q5spec[]={
        {"weight","Q5_K","k2rt.q5k.n16_k256_xor88.v1",n/16,8,2816,K2RT41_READ},
        {"x","Q8_K","k2rt.q8k.pad320.v1",1,8,320,K2RT41_READ},
        {"y","F32","row_major.v1",1,n,4,K2RT41_WRITE}
    };
    const uint64_t padded=(k/32*34+63)/64*64;
    const Spec q8spec[]={
        {"weight","Q8_0","ggml.block_q8_0.v1",n,k/32,34,K2RT41_READ},
        {"x","Q8_0","k2rt.q8_0.row_pad64.v1",1,1,padded,K2RT41_READ},
        {"y","F32","row_major.v1",1,n,4,K2RT41_WRITE}
    };
    const Spec headspec[]={
        {"weight","Q6_K","ggml.block_q6_K.v1",n,8,210,K2RT41_READ},
        {"x","Q8_K","ggml.block_q8_K.v1",1,8,292,K2RT41_READ},
        {"y","F32","row_major.v1",1,n,4,K2RT41_WRITE}
    };
    const Spec downspec[]={
        {"weight","Q8_0","ggml.block_q8_0.v1",260,256,34,K2RT41_READ},
        {"x","Q8_0","k2rt.q8_0.row_pad64.v1",1,1,8704,K2RT41_READ},
        {"y","F32","k2rt.f32.n260_pad272.v1",1,272,4,K2RT41_WRITE}
    };
    const Spec statespec[]={
        {"state_in","F32","k2rt.gdn.hji.v1",4096,128,4,K2RT41_READ},
        {"input_pack","F32","k2rt.gdn.qkv_decay_beta.v1",1,8256,4,K2RT41_READ},
        {"state_out","F32","k2rt.gdn.hji.v1",4096,128,4,K2RT41_WRITE},
        {"y","F32","row_major.v1",32,128,4,K2RT41_WRITE}
    };
    const Spec fourspec[]={
        fmt==Format::Q4 ? Spec{"weight","Q4_K","ggml.block_q4_K.v1",n,8,144,K2RT41_READ}
                        : Spec{"weight","IQ4_XS","ggml.block_iq4_XS.v1",n,8,136,K2RT41_READ},
        {"x","Q8_K","k2rt.q8k.pad320.v1",1,8,320,K2RT41_READ},
        {"y","F32","row_major.v1",1,n,4,K2RT41_WRITE}
    };
    const Spec bspec[]={
        {"weight","BF16","row_major.v1",n,2048,2,K2RT41_READ},
        {"x","BF16","row_major.v1",1,2048,2,K2RT41_READ},
        {"y","F32","row_major.v1",1,n,4,K2RT41_WRITE}
    };
    const Spec mspec[]={
        {"q","I8","k2rt.mac17.q4x16.v1",1,32,2048,K2RT41_READ},
        {"w","I8","k2rt.q5k.mac17.w32x64.v1",n/32,32,2048,K2RT41_READ},
        {"p","F32","k2rt.mac17.p4x32.v1",n/32,32,512,K2RT41_WRITE},
        {"meta","Q5_K","k2rt.q5k.meta16.v1",n,8,16,K2RT41_READ},
        {"x","Q8_K","k2rt.q8k.pad320.v1",1,8,320,K2RT41_READ},
        {"y","F32","row_major.v1",1,n,4,K2RT41_WRITE}
    };
    const Spec *spec=nullptr;
    switch (fmt) {
        case Format::Q5: spec=q5spec; break;
        case Format::Q6: spec=q6spec; break;
        case Format::Q8: spec=q8spec; break;
        case Format::Head: spec=headspec; break;
        case Format::Down: spec=downspec; break;
        case Format::Q4:
        case Format::IQ4: spec=fourspec; break;
        case Format::BF16: spec=bspec; break;
        case Format::Mac17: spec=mspec; break;
        case Format::State: spec=statespec; break;
    }
    k2rt_v04_arg args[8]{};
    for (unsigned i=0;i<r->count;i++) {
        const auto &v=r->views[i];
        const auto &s=spec[i];
        if (v.size!=sizeof(v) || !eq(v.name,s.name) || !eq(v.dtype,s.type) || !eq(v.layout,s.layout) ||
            v.owner!=b->owner || v.generation!=b->generation || v.pd!=b->pd || v.pool!=K2RT41_HBM ||
            v.access!=s.access || !v.allocation || !v.write_id || v.alignment<256 ||
            (v.alignment & (v.alignment-1)) || v.offset%v.alignment || v.rank!=2 || !v.dims ||
            !v.byte_strides || v.dims[0]!=s.rows || v.dims[1]!=s.cols ||
            v.byte_strides[0]!=s.cols*s.stride || v.byte_strides[1]!=s.stride ||
            v.bytes!=s.rows*s.cols*s.stride || v.offset>UINT64_MAX-v.bytes) return K2RT41_INVALID;
        for (unsigned j=0;j<i;j++) {
            const auto &u=r->views[j];
            if (u.allocation==v.allocation && u.offset<v.offset+v.bytes && v.offset<u.offset+u.bytes)
                return K2RT41_INVALID;
        }
        args[i]={v.allocation,v.offset,v.bytes,K2RT_V04_PTR,0};
    }
    unsigned nargs=r->count;
    if (scalars) {
        args[nargs++]={k,0,0,K2RT_V04_U32,0};
        args[nargs++]={n,0,0,K2RT_V04_U32,0};
    }
    auto *native=b->native;
    k2rt_v04_report before{},after{};
    if (k2rt_v04_report_state(native,&before) || !ready(before,b->pd)) return K2RT41_FAILED;
    if (!b->acquire(b->context,r)) return K2RT41_INVALID;
    auto abort=[&]() {
        b->retire=1;
        b->finish(b->context,r,0);
        return K2RT41_FAILED;
    };
    // One exclusive lease covers all views. P is produced and consumed on the same stream.
    const unsigned start=mac?2u:0u;
    k2rt_v04_arg first[5]{};
    if (mac) {
        first[0]=args[0];first[1]=args[1];first[2]=args[2];first[3]=args[6];first[4]=args[7];
        if (k2rt_v04_validate_launch(native,b->pd,producer,first,5)) return abort();
    }
    if (k2rt_v04_validate_launch(native,b->pd,b->kernel,args+start,nargs-start)) return abort();
    auto t=Clock::now();
    if (mac) {
        if (k2rt_v04_launch(native,b->pd,producer,first,5)) {
            out->submit_ns=elapsed(t);
            return abort();
        }
        ++out->launches;
    }
    auto rc=k2rt_v04_launch(native,b->pd,b->kernel,args+start,nargs-start);
    out->submit_ns=elapsed(t);
    if (rc) return abort();
    ++out->launches;
    t=Clock::now();
    rc=k2rt_v04_wait(native,b->pd);
    out->wait_ns=elapsed(t);
    out->waits=1;
    if (rc || k2rt_v04_report_state(native,&after) || !ready(after,b->pd)) return abort();
    out->h2d_bytes=after.h2d_bytes-before.h2d_bytes;
    out->d2h_bytes=after.d2h_bytes-before.d2h_bytes;
    out->d2d_bytes=after.copy_bytes-before.copy_bytes;
    if (after.launches-before.launches!=out->launches || after.waits-before.waits!=1 ||
        after.launch_attempts-before.launch_attempts!=out->launches || out->h2d_bytes || out->d2h_bytes ||
        out->d2d_bytes || before.allocations!=after.allocations || before.releases!=after.releases ||
        before.bindings!=after.bindings || before.code_h2d_bytes!=after.code_h2d_bytes ||
        before.code_d2h_bytes!=after.code_d2h_bytes) return abort();
    b->finish(b->context,r,1);
    return K2RT41_OK;
}
extern "C" int32_t k2rt_q6k_q8k_128_v1(void *b,const k2rt41_request_v1 *r,k2rt41_stats_v1 *s) {
    return execute(b,r,s,Format::Q6);
}
extern "C" int32_t k2rt_q5k_q8k_m1_v1(void *b,const k2rt41_request_v1 *r,k2rt41_stats_v1 *s) {
    return execute(b,r,s,Format::Q5);
}
extern "C" int32_t k2rt_q8_0_m1_v1(void *b,const k2rt41_request_v1 *r,k2rt41_stats_v1 *s) {
    return execute(b,r,s,Format::Q8);
}
extern "C" int32_t k2rt_q6k_head_m1_v1(void *b,const k2rt41_request_v1 *r,k2rt41_stats_v1 *s) {
    return execute(b,r,s,Format::Head);
}
extern "C" int32_t k2rt_hc_down_m1_v1(void *b,const k2rt41_request_v1 *r,k2rt41_stats_v1 *s) {
    return execute(b,r,s,Format::Down);
}
extern "C" int32_t k2rt_gdn_recurrent_m1_v1(void *b,const k2rt41_request_v1 *r,k2rt41_stats_v1 *s) {
    return execute(b,r,s,Format::State);
}
extern "C" int32_t k2rt_q4k_m1_v1(void *b,const k2rt41_request_v1 *r,k2rt41_stats_v1 *s) {
    return execute(b,r,s,Format::Q4);
}
extern "C" int32_t k2rt_iq4xs_m1_v1(void *b,const k2rt41_request_v1 *r,k2rt41_stats_v1 *s) {
    return execute(b,r,s,Format::IQ4);
}

extern "C" int32_t k2rt_bf16_m1_v1(void *b,const k2rt41_request_v1 *r,k2rt41_stats_v1 *s) {
    return execute(b,r,s,Format::BF16);
}
extern "C" int32_t k2rt_q5k_mac17_m1_v1(void *b,const k2rt41_request_v1 *r,k2rt41_stats_v1 *s) {
    auto *pair=static_cast<k2rt_mac17_binding_v1 *>(b);
    if (!pair || pair->size!=sizeof(*pair)) return execute(nullptr,r,s,Format::Mac17);
    return execute(&pair->fold,r,s,Format::Mac17,pair->product);
}
