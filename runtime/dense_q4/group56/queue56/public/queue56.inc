// SPDX-License-Identifier: MIT
// Included after duo56.inc. No image, scratch or context creation is allowed here.
bool common_q4_queue56(CommonQ4Workspace& work,Kernel& glu,const QueueBranch56& v,QueueReport56& out){
    std::lock_guard<std::recursive_mutex> lock(mutex);
    out={};
    auto& s=*work.impl_;
    auto& a=*s.activation;
    const int f=v.width,k=2048,id=0;
    const bool qkv=f==256;
    int pd=-1;
    if((!qkv && f!=5632 && f!=6144) || v.runtime!=&mutex || !v.generation ||
       s.id!=id || s.pending || s.preparing || s.post_pending || s.crop_pending || s.crop_running ||
       s.tp_mode || s.tp_padded_output || s.prepare_only || s.submit_only || s.post_only || s.crop_only ||
       a.profile || a.valid || a.epoch==UINT64_MAX || !a.quant || !a.scale || !v7_gemv_enabled())return false;
    check(xpu_current_device(&pd));
    if(pd!=id)return false;
    for(int i:{57,59,64}){
        if(i==64 && qkv)continue;
        auto& p=s.programs[i];
        if(!p.fn || !p.code || p.id!=id)return false;
    }
    const size_t cap=qkv?k:f;
    if(a.quant->size()<aligned(cap+256) || a.scale->size()<aligned((cap/32)*4+256))return false;
    const auto* opt=std::getenv("KUNLUN_XDNN_SWIGLU");
    const SwiGLULayout layout{f,1,f*4,f*4,f*4,InputType::f32};
    if(!qkv && ((opt && !std::strcmp(opt,"0")) || *swiglu_reason(layout) ||
        !s.w8_i32 || s.w8_i32->size()<17408 || glu.impl_->id!=id ||
        glu.impl_->submit_glu || !glu.impl_->vendor || glu.impl_->vendor->get_stream()!=nullptr))return false;
    if(qkv && (v.h.root || v.h.bytes || v.h.offset))return false;
    struct Region{uintptr_t p,end;} all[14];
    int used=0;
    auto add=[&](QueueView56 b,size_t bytes,size_t align)->void*{
        auto base=uintptr_t(b.root);
        if(!base || !bytes || b.bytes>UINTPTR_MAX-base || b.offset>b.bytes ||
           bytes>b.bytes-b.offset || (base+b.offset)%align || used>=14)return nullptr;
        const auto p=base+b.offset;
        for(int j=0;j<used;j++)if(all[j].p<p+bytes && p<all[j].end)return nullptr;
        all[used++]={p,p+bytes};return reinterpret_cast<void*>(p);
    };
    const void* x=add(v.x,k*4,64);
    void* h=qkv?nullptr:add(v.h,f*4,64);
    if(!x || (!qkv&&!h))return false;
    void *y[3];const void *w[3],*ws[3];
    const int n[3]={qkv?k:f,f,qkv?f:k};
    for(int i=0;i<3;i++){
        const auto* p=v.w[i];const bool down=!qkv&&i==2;
        if(!p || !v.weight_generation[i] || p->generation()!=v.weight_generation[i] ||
           !p->statistics().uploads || !p->v7_ready() || p->v7_wave102()!=down ||
           p->v7_wave60() || p->v7_super96() || p->pp_w8_ready() || p->pp_w4_ready())return false;
        auto info=p->info();
        const int d=down?f:k;
        if(info.device!=id || info.k!=d || info.n!=n[i] || info.kp!=d || info.np!=n[i] ||
           info.abi_version!=1 || info.quant_type!=2 || info.layout!=1 || info.scale_order!=1 ||
           info.scale_offset!=size_t(d)*n[i]/2 || info.payload_bytes<size_t(d/32)*n[i]*18)return false;
        w[i]=add(v.packed[i],info.payload_bytes,256);
        const size_t bytes=4*n[i];
        y[i]=add(v.y[i],bytes,64);
        ws[i]=p->w8_scales_data();
        if(!w[i] || w[i]!=p->data() || !y[i] || !add({const_cast<void*>(ws[i]),bytes,0},bytes,64))return false;
    }
    auto scratch=[&](auto& b){return add({b->data(),b->size(),0},b->size(),64);};
    void *aq=scratch(a.quant),*as=scratch(a.scale);
    const void *eye=qkv?nullptr:scratch(s.w8_i32),*nil=nullptr;
    if(!aq || !as || (!qkv&&!eye))return false;

    // Commit point. Caller owns an idle default stream and all descriptors.
    // A failing drain identifies the entire unretired interval, not one guessed op.
    out.generation=v.generation;
    auto status=[&](int rc,const char* op){
        if(rc){
            std::fprintf(stderr,"K2RT_QUEUE56 error generation=%llu stage=%s submitted=%u complete=%u status=%d\n",
                (unsigned long long)v.generation,op,out.submitted,out.completed,rc);
            check(rc);
        }
    };
    auto drain=[&](){
        ++out.waits;
        diagnostic_tensor("queue56.complete");
        status(xpu_wait(),"drain");
        out.completed=out.submitted;
    };
    auto quant=[&](const void* input,int d){
        diagnostic_tensor("queue56.slot57");
        status(native_launch_status(s.programs[57],
            {native_arg(aq),native_arg(as),native_arg(input),native_arg(d)},16),"quant");
        ++out.submitted;++out.quant;
    };
    auto generic=[&](int index,int count){
        void* second=count==2?y[index+1]:nullptr;
        const void* other=count==2?w[index+1]:nil;
        const void* scale=count==2?ws[index+1]:nil;
        diagnostic_tensor("queue56.slot59");
        status(native_launch_status(s.programs[59],
            {native_arg(y[index]),native_arg(second),native_arg(nil),
             native_arg(w[index]),native_arg(other),native_arg(nil),native_arg(aq),native_arg(as),
             native_arg(ws[index]),native_arg(scale),native_arg(nil),
             native_arg(count),native_arg(n[index]),native_arg(k)},8),"generic");
        ++out.submitted;++out.generic;
    };
    // No exceptions may escape past in-flight buffers or trigger original-path retry.
    try{
        common_invalidate(a);s.last_components=0;
        quant(x,k);
        if(qkv){
            generic(0,1);
            if(v.segmented)drain();
        }
        const int first=qkv?1:0;
        generic(first,v.pair?2:1);
        if(!v.pair){
            if(v.segmented)drain();
            generic(first+1,1);
        }
        if(!qkv){
            if(v.segmented)drain();
            diagnostic_tensor("queue56.xdnn");
            const size_t size=4*f;
            require(swiglu_submit(glu,id,h,size,y[0],size,y[1],size,layout));
            require(glu.impl_->vendor->get_stream()==nullptr);
            ++out.submitted;++out.glu;
            if(v.segmented)drain();
            quant(h,f);
            const int one=1;
            diagnostic_tensor("queue56.slot64");
            status(native_launch_status(s.programs[64],
                 {native_arg(y[2]),native_arg(nil),native_arg(nil),native_arg(w[2]),native_arg(nil),
                  native_arg(nil),native_arg(aq),native_arg(as),native_arg(ws[2]),native_arg(nil),
                  native_arg(nil),native_arg(eye),native_arg(k),native_arg(f),native_arg(one)},8),"wave102");
            ++out.submitted;++out.wave;
        }
        drain();
        s.last_values=aq;s.last_scales=as;s.last_rows=1;s.last_kp=qkv?k:f;s.last_components=1;
        s.stats.calls+=3;matmuls[id]+=3;
        diagnostic_tensor(nullptr);
        return true;
    }catch(...){
        std::fprintf(stderr,"K2RT_QUEUE56 exception generation=%llu submitted=%u complete=%u\n",
            (unsigned long long)v.generation,out.submitted,out.completed);
        std::abort();
    }
}
