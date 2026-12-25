// SPDX-License-Identifier: MIT
// Synchronous pair for two equal-width V7 generic GEMV matrices only.
static thread_local uint64_t duo56_calls=0;
uint64_t common_q4_duo56_count(){return duo56_calls;}
bool common_q4_duo56(CommonQ4Workspace& work,int id,void* y0,void* y1,
                     const CommonQ4Weight& w0,const CommonQ4Weight& w1,
                     const CommonQ4ActivationLease* lease,const void* x,uint64_t generation) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto& s=*work.impl_;
    auto& a=*s.activation;
    const int k=2048,n=w0.info().n,two=2;
    if(id<0 || id>1 || (s.id!=-1 && id!=s.id) || (n!=256 && n!=5632 && n!=6144) ||
       s.pending || s.preparing || s.post_pending || s.crop_pending || s.crop_running ||
       s.tp_mode || s.tp_padded_output || s.prepare_only || s.submit_only || s.post_only || s.crop_only ||
       a.profile || !v7_gemv_enabled() || !generation || bool(lease)!=(n==256))return false;
    if(lease){
        const auto& l=*lease->impl_;
        if(!a.v7_m1 || a.w8_pp || !a.quant || !a.scale || id!=s.id ||
           !lease->matches(id,k,1,InputType::f32,generation) || lease->chunks()!=1 ||
           l.storage!=s.activation || l.input!=x || l.input_bytes!=k*4)return false;
        const auto c=lease->chunk(0);
        if(c.first || c.kp!=k || c.rows!=1 || c.padded_rows!=1 || c.components!=1 ||
           c.values!=a.quant->data() || c.scales!=a.scale->data() ||
           c.values_bytes<k || c.values_bytes>a.quant->size() ||
           c.scales_bytes<k/32*4 || c.scales_bytes>a.scale->size())return false;
    }else if(a.valid)return false;
    struct Span{uintptr_t start,end;};
    Span spans[9]; int used=0;
    auto add=[&](const void* p,size_t b,size_t alignment){
        uintptr_t x=uintptr_t(p);
        if(!x || !b || x%alignment || b>UINTPTR_MAX-x || used>=9)return false;
        for(int i=0;i<used;++i)if(x<spans[i].end && spans[i].start<x+b)return false;
        spans[used++]={x,x+b}; return true;
    };
    if(!add(y0,n*4,64) || !add(y1,n*4,64) || !add(x,k*4,64))return false;
    for(auto w:{&w0,&w1}){
        const auto info=w->info();
        if(info.device!=id || info.abi_version!=1 || info.quant_type!=2 || info.layout!=1 ||
           info.scale_order!=1 || info.k!=k || info.n!=n || info.kp!=k || info.np!=n ||
           info.scale_offset!=size_t(n)*k/2 || info.payload_bytes<size_t(n)*64*18 ||
           !w->generation() || !w->v7_ready() ||
           w->pp_w4_ready() || w->pp_w8_ready() || w->v7_wave60() || w->v7_wave102() ||
           w->v7_super96() || !add(w->data(),info.payload_bytes,256) ||
           !add(w->w8_scales_data(),n*4,64))return false;
    }
    const void* z=nullptr;
    const void* W0=w0.data();const void* W1=w1.data();
    const void* ws0=w0.w8_scales_data();const void* ws1=w1.w8_scales_data();
    for(const auto* b:{a.quant.get(),a.scale.get()})if(b && !add(b->data(),b->size(),64))return false;
    select(id);
    if(!lease){
        s.id=id;
        common_invalidate(a);
        s.last_components=0;
        native_reserve(a.quant,id,aligned(size_t(k)+256));
        native_reserve(a.scale,id,aligned(size_t(k/32)*4+256));
        used=7;
        if(!add(a.quant->data(),a.quant->size(),64) || !add(a.scale->data(),a.scale->size(),64))return false;
    }
    void* aq=a.quant->data();void* as=a.scale->data();
    if(!lease){
        native_launch(common_program(s,57,"kunlun-m1-quant-q8"),
            {native_arg(aq),native_arg(as),native_arg(x),native_arg(k)},16);
        ++first56_counts.m1;
    }
    native_launch(common_program(s,59,"kunlun-q4-q8-gemv-gen",true),
        {native_arg(y0),native_arg(y1),native_arg(z),native_arg(W0),native_arg(W1),native_arg(z),
         native_arg(aq),native_arg(as),native_arg(ws0),native_arg(ws1),native_arg(z),
         native_arg(two),native_arg(n),native_arg(k)},8);
    check(xpu_wait());
    ++duo56_calls;
    s.stats.calls+=2;matmuls[id]+=2;
    if(lease){a.stats.prepared_matmuls+=2;a.stats.prepared_chunks+=2;}
    s.last_values=aq;s.last_scales=as;
    s.last_rows=1;s.last_kp=k;s.last_components=1;
    return true;
}
