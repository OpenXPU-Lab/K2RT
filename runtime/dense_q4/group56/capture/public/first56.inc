// SPDX-License-Identifier: MIT
// Included after q4-activation.inc. A fresh lease, on the synchronous V7
// matmul path only. Caller supplies typed live spans and owns all outputs.
bool common_q4_first56(CommonQ4Workspace& work,int id,void* y,const CommonQ4Weight& weight,
                       const void* x,int m,uint64_t generation,CommonQ4ActivationLease& lease) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto& s=*work.impl_;
    auto& a=*s.activation;
    auto& l=*lease.impl_;
    const auto shape=weight.info();
    const int k=2048;
    const bool one=m==1;
    if(id<0 || id>1 || shape.device!=id || shape.k!=k ||
       (shape.n!=2048 && shape.n!=5632 && shape.n!=6144) ||
       !generation || m<1 || m>512 || !x || !y || (uintptr_t(x)|uintptr_t(y))%64 ||
       !weight.generation() || !weight.v7_ready() || weight.v7_wave60() ||
       weight.v7_super96() || weight.v7_wave102() || weight.pp_w4_ready() ||
       weight.pp_w8_ready() || !weight.w8_scales_data() || !weight.data() ||
       (s.id!=-1 && s.id!=id) || s.pending || s.preparing || s.post_pending ||
       s.crop_pending || s.crop_running || s.tp_mode || s.tp_padded_output ||
       s.prepare_only || s.submit_only || s.post_only || s.crop_only ||
       l.storage || !l.chunks.empty() || a.valid || a.profile ||
       (one ? !v7_gemv_enabled() :
         (!w8_pp_enabled() || !w8_pt_enabled() || !w8_quant_sdnn_enabled() || !w8_needs_perrow(k))))
        return false;
    const size_t xb=size_t(m)*k*4, yb=size_t(m)*shape.n*4;
    auto separate=[](const void* p,size_t len,const void* q,size_t bytes){
        const auto b=uintptr_t(p),e=uintptr_t(q);
        return len<=UINTPTR_MAX-b && bytes<=UINTPTR_MAX-e && (b+len<=e || e+bytes<=b);
    };
    if(!separate(x,xb,y,yb) || !separate(x,xb,weight.data(),shape.payload_bytes) ||
       !separate(y,yb,weight.data(),shape.payload_bytes) ||
       !separate(x,xb,weight.w8_scales_data(),size_t(shape.n)*4) ||
       !separate(y,yb,weight.w8_scales_data(),size_t(shape.n)*4))return false;
    for(const auto* b:{a.quant.get(),a.scale.get()})if(b &&
       (!separate(x,xb,b->data(),b->size()) || !separate(y,yb,b->data(),b->size())))return false;

    l.chunks.reserve(1);
    const auto before=first56_counts;
    common_q4_matmul(work,id,y,weight,x,m,InputType::f32);
    // The ordinary first projection has now waited. Fail closed if any
    // alternative mode, queue or scratch allocation was used.
    const size_t qb=aligned(one?size_t(k)+256:size_t(2)*m*k);
    const size_t sb=aligned(one?size_t(k/32)*4+256:size_t(2)*m*4+64);
    if(a.valid || !a.epoch || s.id!=id || s.last_rows!=m || s.last_kp!=k ||
       s.last_components!=(one?1:2) || !a.quant || !a.scale ||
       s.last_values!=a.quant->data() || s.last_scales!=a.scale->data() ||
       a.quant->size()<qb || a.scale->size()<sb ||
       first56_counts.m1!=before.m1+one || first56_counts.pp!=before.pp+!one ||
       first56_counts.done!=before.done+1)return false;
    l.chunks.push_back({s.last_values,s.last_scales,0,m,m,k,one?1:2,qb,sb});
    l.storage=s.activation; l.epoch=a.epoch; l.generation=generation;
    l.id=id; l.k=k; l.m=m; l.type=InputType::f32; l.input=x; l.input_bytes=xb;
    a.v7_m1=one; a.w8_pp=!one; a.w8_quant_mode=one?1:2;
    a.valid=true;
    ++first56_counts.handoffs;
    return true;
}
