// SPDX-License-Identifier: Apache-2.0
#include "dense41.h"
#include <cassert>
#include <cstdio>
#include <cstring>
static k2rt_v04_report state{};
static int failure, reserved, publishes, cancels;
static bool acquire_ok=true;
static int acquire(void *,const k2rt41_request_v1 *r) {
    if (!acquire_ok || r->views[0].write_id!=1) return 0;
    assert(++reserved==1);
    return 1;
}
static void finish(void *,const k2rt41_request_v1 *,int ok) {
    assert(--reserved==0);
    if (ok) ++publishes; else ++cancels;
}
extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *,k2rt_v04_report *p) {
    *p=state;
    return 0;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *,uint32_t pd,uint64_t k,
                                                 const k2rt_v04_arg *a,size_t n) {
    assert(reserved && !pd);
    if (k==98) {
        assert(n==5 && a[3].value==2048 && a[0].bytes==4096*a[4].value);
        assert(a[1].bytes==4096 && a[2].bytes==a[4].value*4);
        return 0;
    }
    if (k==99) {
        assert(n==5 && a[3].value==2048 && a[0].bytes==65536 && a[1].bytes==2048*a[4].value);
        assert(a[2].bytes==512*a[4].value && !state.pending_mask);
        return 0;
    }
    if (k==100) {
        assert(n==6 && a[4].value==2048 && a[0].bytes==512*a[5].value && a[1].bytes==128*a[5].value);
        assert(a[2].bytes==2560 && a[3].bytes==4*a[5].value && a[0].value==12);
        assert(!state.pending_mask);
        return failure==5;
    }
    if (k==96 || k==97) {
        assert(n==5 && a[3].value==2048 && a[0].bytes==(k==96 ? 1152:1088)*a[4].value);
        assert(a[1].bytes==2560 && a[2].bytes==a[4].value*4);
        return 0;
    }
    if (k==95) {
        assert(n==6 && a[4].kind==K2RT_V04_U32 && a[5].kind==K2RT_V04_U32);
        assert(a[4].value==128 && a[5].value==32 && a[0].bytes==2097152);
        assert(a[1].bytes==33024 && a[2].bytes==2097152 && a[3].bytes==16384);
        return 0;
    }
    if (k==93 || k==94) {
        assert(n==5 && a[3].kind==K2RT_V04_U32 && a[4].kind==K2RT_V04_U32);
        if (k==93) {
            assert(a[3].value==2048 && a[0].bytes==1680*a[4].value);
            assert(a[1].bytes==2336 && a[2].bytes==4*a[4].value);
        } else {
            assert(a[3].value==8192 && a[4].value==260 && a[0].bytes==2263040);
            assert(a[1].bytes==8704 && a[2].bytes==1088);
        }
        return 0;
    }
    if (k==92) {
        unsigned long long stride=a[3].value/32*34;
        assert(n==5 && a[3].kind==K2RT_V04_U32 && a[4].kind==K2RT_V04_U32);
        assert(a[0].bytes==stride*a[4].value && a[1].bytes==(stride+63)/64*64 && a[2].bytes==4*a[4].value);
        return 0;
    }
    if (k==91) {
        assert(n==5 && a[3].kind==K2RT_V04_U32 && a[3].value==2048 && a[4].kind==K2RT_V04_U32);
        assert(a[0].bytes==1408*a[4].value && a[1].bytes==2560 && a[2].bytes==4*a[4].value);
        return 0;
    }
    assert(k==90 && n==4);
    unsigned bytes[]={215040,2336,4096,512};
    for (unsigned i=0;i<4;++i)
        assert(a[i].kind==K2RT_V04_PTR && a[i].value==10+i && a[i].bytes==bytes[i] && a[i].offset==256);
    return failure==1;
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *,uint32_t,uint64_t id,
                                       const k2rt_v04_arg *,size_t) {
    ++state.launch_attempts;
    if (id==99) assert(!state.pending_mask);
    if (id==100) assert(state.pending_mask);
    if (failure==2 || (failure==6 && id==100)) return -1;
    ++state.launches; state.pending_mask=1;
    return 0;
}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *,uint32_t) {
    ++state.waits;
    if (failure==3) return -1;
    if (failure==4) ++state.d2h_bytes;
    state.pending_mask=0;
    return 0;
}
int main() {
    state.pd_mask=1;
    uint64_t dims[][2]={{128,8},{1,8},{128,8},{1,128}};
    uint64_t strides[][2]={{1680,210},{2336,292},{32,4},{512,4}};
    const char *names[]={"weight","x","sums","y"};
    const char *types[]={"Q6_K","Q8_K","I32","F32"};
    const char *layouts[]={"ggml.block_q6_K.v1","ggml.block_q8_K.v1","row_major.v1","row_major.v1"};
    k2rt41_view_v1 v[4]{};
    for (unsigned i=0;i<4;i++) v[i]={sizeof(v[0]),0,1,i<2?1u:2u,7,8,10+i,1,256,
        dims[i][0]*strides[i][0],names[i],types[i],layouts[i],2,256,dims[i],strides[i]};
    const char *hash="d07d7c84f0546129ced95c94f73dbf14b363d6a2b17aadea2800d8e2fa3895b3";
    k2rt41_request_v1 req{sizeof(req),4,"dense.m1","k2rt_dense_q6k_q8k_m1",
        "ggml-q6k-q8k-i32-k256-f32-ordered-v1",hash,v,nullptr,0};
    k2rt_dense_binding_v1 b{sizeof(b),0,7,8,90,reinterpret_cast<k2rt_v04_session *>(&state),
                            hash,nullptr,acquire,finish,0};
    k2rt41_stats_v1 stats{};stats.size=sizeof(stats);
    k2rt41_operator_v1 op=k2rt_q6k_q8k_128_v1;
    auto call=[&]{return op(&b,&req,&stats);};
    assert(call()==0 && publishes==1 && stats.launches==1 && stats.waits==1);
    auto reject=[&](auto &field,auto bad){
        auto old=field;field=bad;
        assert(call()==K2RT41_INVALID && !reserved && !stats.launches && !b.retire);
        field=old;
    };
    reject(v[1].allocation,10); reject(v[0].pd,1); reject(v[2].access,1);
    reject(v[1].bytes,2304); reject(v[1].layout,"same-size"); reject(v[0].write_id,2);
    reject(v[2].generation,9); reject(v[2].owner,3); reject(v[1].alignment,64);
    reject(v[0].offset,UINT64_MAX-255); reject(v[0].offset,1); reject(v[3].pool,2);
    reject(strides[1][1],1); reject(dims[1][0],2); reject(req.manifest_sha256,"bad");
    reject(acquire_ok,false);
    req.numeric_contract="different";
    assert(call()==K2RT41_UNSUPPORTED && state.launch_attempts==1);
    req.numeric_contract="ggml-q6k-q8k-i32-k256-f32-ordered-v1";
    for (failure=1;failure<=4;++failure) {
        b.retire=0;state={};state.pd_mask=1;
        assert(call()==K2RT41_FAILED && b.retire && !reserved && cancels==failure && publishes==1);
        assert(call()==K2RT41_INVALID && state.launch_attempts<=1);
    }
    state={};state.pd_mask=1;failure=0;b.retire=0;b.kernel=91;
    b.manifest_sha256=req.manifest_sha256="9d2af616d43dd574abb8f1fb25e3fe82530cbe7de20f82cae86c830a0263aeb6";
    req.count=3;req.implementation="k2rt41_gdn_q5k_m1";
    req.numeric_contract="q5k-xor88-q8k-affine-k256-f32-ordered-v1";
    op=k2rt_q5k_q8k_m1_v1;
    v[0].dtype="Q5_K";v[0].layout="k2rt.q5k.n16_k256_xor88.v1";
    strides[0][0]=22528;strides[0][1]=2816;
    v[1].layout="k2rt.q8k.pad320.v1";
    v[1].bytes=strides[1][0]=2560;strides[1][1]=320;
    v[2]=v[3];
    const unsigned shapes[]={16,512,12288};
    for (auto n:shapes) {
        dims[0][0]=n/16;v[0].bytes=1408*n;
        dims[3][1]=n;v[2].bytes=strides[3][0]=4*n;
        assert(call()==0);
        reject(v[0].layout,"ggml.block_q5_K.v1");
        reject(v[1].layout,"ggml.block_q8_K.v1");
    }
    dims[3][1]=128;
    assert(call()==K2RT41_UNSUPPORTED && publishes==4);
    b.kernel=92;req.implementation="k2rt41_q8_0_m1";
    req.numeric_contract="q8_0-i32-k32-f32-ordered-v1";
    b.manifest_sha256=req.manifest_sha256="1f452bd9eff7f629907be24d410942c12c346f071ffc4ed221cfea04f9d55399";
    op=k2rt_q8_0_m1_v1;
    v[0].dtype=v[1].dtype="Q8_0";v[0].layout="ggml.block_q8_0.v1";
    v[1].layout="k2rt.q8_0.row_pad64.v1";dims[1][1]=1;
    unsigned pairs[][2]={{256,16},{256,512},{256,8192},{512,2048},{2048,512}};
    for (auto &pair:pairs) {
        auto k=pair[0],n=pair[1];
        dims[0][0]=n;dims[0][1]=k/32;strides[0][1]=34;strides[0][0]=34*k/32;
        v[0].bytes=n*strides[0][0];
        v[1].bytes=strides[1][0]=strides[1][1]=(strides[0][0]+63)/64*64;
        dims[3][1]=n;v[2].bytes=strides[3][0]=4*n;
        assert(call()==0);
        reject(v[1].bytes,1);
        reject(v[1].layout,"ggml.block_q8_0.v1");
    }
    dims[3][1]=260;
    assert(call()==K2RT41_UNSUPPORTED && publishes==9);
    b.kernel=94;op=k2rt_hc_down_m1_v1;
    req.implementation="k2rt41_hc_down_m1";
    req.numeric_contract="q8_0-i32-k32-f32-ordered-pad272-v1";
    b.manifest_sha256=req.manifest_sha256="463dcda4348dfccd4702f2de485e6fca8a625ef71808183705ab1a4f0a8c5354";
    dims[0][0]=260;dims[0][1]=256;
    strides[0][0]=8704;v[0].bytes=2263040;
    v[1].bytes=strides[1][0]=strides[1][1]=8704;
    v[2].layout="k2rt.f32.n260_pad272.v1";
    assert(call()==K2RT41_UNSUPPORTED);
    dims[3][1]=272;v[2].bytes=strides[3][0]=1088;
    assert(call()==0);
    reject(v[2].bytes,1040);reject(v[2].layout,"row_major.v1");
    b.kernel=93;op=k2rt_q6k_head_m1_v1;
    req.implementation="k2rt41_q6k_head_m1";
    req.numeric_contract="ggml-q6k-q8k-i32-k256-f32-ordered-v1";
    b.manifest_sha256=req.manifest_sha256="921403b50920ec9ffb0a5c00dde40d905c2d6865683a8b0b4310c90371cf9815";
    v[0].dtype=types[0];v[0].layout=layouts[0];
    v[1].dtype=types[1];v[1].layout=layouts[1];v[2].layout=layouts[3];
    dims[0][1]=dims[1][1]=8;
    strides[0][0]=1680;strides[0][1]=210;
    v[1].bytes=strides[1][0]=2336;strides[1][1]=292;
    assert(call()==K2RT41_UNSUPPORTED);
    unsigned vocab[]={128,4096,248320};
    for (auto n:vocab) {
        dims[0][0]=dims[3][1]=n;
        v[0].bytes=n*1680;v[2].bytes=strides[3][0]=n*4;
        assert(call()==0);
        reject(v[1].bytes,2304);reject(req.manifest_sha256,hash);
    }
    assert(publishes==13);
    b.kernel=95;op=k2rt_gdn_recurrent_m1_v1;
    req.count=4;req.operation="gdn.step.m1";req.implementation="k2rt41_gdn_recurrent_m1";
    req.numeric_contract="gdn-f32-tree32-ftz-nofma-v1";
    b.manifest_sha256=req.manifest_sha256="8c883e9383cdaeb84fe2c8275b295cc3be05aa30fb0bafd6ebc823c7926a3f22";
    uint64_t m[][2]={{4096,128},{1,8256},{4096,128},{32,128}};
    uint64_t pitch[][2]={{512,4},{33024,4},{512,4},{512,4}};
    const char *labels[]={"state_in","input_pack","state_out","y"};
    const char *formats[]={"k2rt.gdn.hji.v1","k2rt.gdn.qkv_decay_beta.v1","k2rt.gdn.hji.v1","row_major.v1"};
    for (unsigned i=0;i<4;i++) v[i]={sizeof(v[0]),0,1,i<2?1u:2u,7,8,10+i,1,256,
        m[i][0]*pitch[i][0],labels[i],"F32",formats[i],2,256,m[i],pitch[i]};
    assert(call()==0 && publishes==14);
    reject(v[2].allocation,10);reject(v[2].access,1);reject(v[1].layout,"k2rt.gdn.qkv_log_beta.v1");
    reject(v[1].bytes,32768);reject(v[3].generation,7);reject(pitch[2][0],128);
    req.operation="dense.m1";req.count=3;
    const unsigned ns[]={512,12288};
    for (int iq=0;iq<=1;++iq) {
        b.kernel=96+iq;op=iq?k2rt_iq4xs_m1_v1:k2rt_q4k_m1_v1;
        req.implementation=iq?"k2rt41_iq4xs_m1":"k2rt41_q4k_m1";
        req.numeric_contract=iq?"ggml-iq4xs-q8k-i32-k256-f32-ordered-v1":"ggml-q4k-q8k-affine-k256-f32-ordered-v1";
        b.manifest_sha256=req.manifest_sha256=iq?"0b8ff7249f66cb600c155826f86c65c23f610456fc4923953c6e1f9163d5848f":
            "4deff6d45984d31be391b6c1a8b6822ff52878e21b5bd061a1b04afab5dd2ac4";
        unsigned width=iq?136:144;
        for (unsigned n:ns) {
            uint64_t dim[][2]={{n,8},{1,8},{1,n}};
            uint64_t steps[][2]={{8*width,width},{2560,320},{4*n,4}};
            const char *kind[]={iq?"IQ4_XS":"Q4_K","Q8_K","F32"};
            const char *layout[]={iq?"ggml.block_iq4_XS.v1":"ggml.block_q4_K.v1","k2rt.q8k.pad320.v1","row_major.v1"};
            for (unsigned i=0;i<3;i++) v[i]={sizeof(v[0]),0,1,i<2?1u:2u,7,8,10+i,1,256,
                dim[i][0]*steps[i][0],names[i==2?3:i],kind[i],layout[i],2,256,dim[i],steps[i]};
            assert(call()==0);
            reject(v[0].layout,iq?"ggml.block_q4_K.v1":"ggml.block_iq4_XS.v1");
            reject(v[1].bytes,2336);
            dim[2][1]=16;
            assert(call()==K2RT41_UNSUPPORTED);
        }
    }
    assert(publishes==18);
    b.kernel=98;op=k2rt_bf16_m1_v1;
    req.implementation="k2rt41_bf16_m1";req.numeric_contract="ggml-bf16-bf16-f32-avx2-tree32-v1";
    b.manifest_sha256=req.manifest_sha256="242dc3b4cb5a2d1e14d2fda76de962dddd0904807ab5b20dc28c95931c21feb8";
    const unsigned widths[]={64,128,512};
    for (unsigned n:widths) {
        uint64_t dim[][2]={{n,2048},{1,2048},{1,n}};
        uint64_t steps[][2]={{4096,2},{4096,2},{4*n,4}};
        for (unsigned i=0;i<3;i++) v[i]={sizeof(v[0]),0,1,i<2?1u:2u,7,8,10+i,1,256,
            dim[i][0]*steps[i][0],names[i==2?3:i],i==2?"F32":"BF16","row_major.v1",2,256,dim[i],steps[i]};
        assert(call()==0);reject(v[1].dtype,"F16");
    }
    assert(publishes==21);
    b.kernel=100;op=k2rt_q5k_mac17_m1_v1;
    req.implementation="k2rt41_q5k_fold_m1";req.numeric_contract="q5k-mac17-k16-affine-k256-f32-ordered-v1";
    b.manifest_sha256=req.manifest_sha256="d8b10e14bd0481060db12d26f892add09a9c667bbb416e67d57c5d5ec0630d52";
    k2rt_mac17_binding_v1 pair{sizeof(pair),b,99};
    k2rt41_view_v1 six[6]{};
    req.views=six;req.count=6;
    const char *keys[]={"q","w","p","meta","x","y"};
    const char *mt[]={"I8","I8","F32","Q5_K","Q8_K","F32"};
    const char *ml[]={"k2rt.mac17.q4x16.v1","k2rt.q5k.mac17.w32x64.v1","k2rt.mac17.p4x32.v1",
        "k2rt.q5k.meta16.v1","k2rt.q8k.pad320.v1","row_major.v1"};
    for (unsigned n:ns) {
        uint64_t dim[][2]={{1,32},{n/32,32},{n/32,32},{n,8},{1,8},{1,n}};
        uint64_t steps[][2]={{65536,2048},{65536,2048},{16384,512},{128,16},{2560,320},{4*n,4}};
        for (unsigned i=0;i<6;i++) six[i]={sizeof(six[0]),0,1,(i==2||i==5)?2u:1u,7,8,10+i,1,256,
            dim[i][0]*steps[i][0],keys[i],mt[i],ml[i],2,256,dim[i],steps[i]};
        auto run=[&]{return op(&pair,&req,&stats);};
        assert(run()==0 && stats.launches==2 && stats.waits==1);
        six[2].allocation=11;assert(run()==K2RT41_INVALID);six[2].allocation=12;
        pair.product=100;assert(run()==K2RT41_INVALID);pair.product=99;
        if (n==12288) {
            failure=5;
            assert(run()==K2RT41_FAILED && pair.fold.retire && !stats.launches && !reserved);
            pair.fold.retire=0;failure=6;
            assert(run()==K2RT41_FAILED && pair.fold.retire && stats.launches==1 && !stats.waits);
            assert(state.pending_mask && !reserved && run()==K2RT41_INVALID && publishes==23);
        }
    }
    std::puts("PASS MAIN41 borrowed views, accounting, rejection and fault retirement");
}
