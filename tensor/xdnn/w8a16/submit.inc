// Included by the trusted KL1 provider. All roles were checked by Rust.
// All calls use ctx's stream. Only the owner decides whether it is safe to wait.
int k2rt_submit_w8a16(baidu::xpu::api::Context *ctx, const k2rt_tensor_pool_op_v1& d,
                      const uint64_t *v) {
    namespace api = baidu::xpu::api;
    using H = ::float16;
    static_assert(sizeof(H)==2 && sizeof(float)==4);
    const bool chain=d.op==K2RT_TENSOR_MLP_W8A16;
    const int64_t m=d.shape[0], n=d.shape[1], k=d.shape[2], tile=d.shape[3];
    const int64_t span=chain ? m*(2*n>k ? 2*n : k) : (m<tile ? m : tile)*n;
    auto pitch=[](int64_t bytes) { return ((bytes+255)&~int64_t(255))+4096; };
    const auto start=v[6]+4352;
    const auto fpitch=pitch(4*span);
    auto fp=[&](int i) { return reinterpret_cast<float*>(start+i*fpitch); };
    auto hp=[&](int i) { return reinterpret_cast<H*>(start+4*fpitch+i*pitch(2*span)); };
    const auto *x=reinterpret_cast<const H*>(v[0]);
    auto *y=reinterpret_cast<H*>(v[7]);
    auto project=[&](int slot, const H *src,H *dst,int64_t out,int64_t in)->int {
        const auto *w=reinterpret_cast<const int8_t*>(v[slot]);
        const auto *g=reinterpret_cast<const float*>(v[slot+1]);
        const auto act=api::Activation_t(api::Activation_t::LINEAR);
        int rc=api::fc_fusion<H,int8_t,H,int8_t>(
            ctx,src,w,dst,m,out,in,false,true,nullptr,g,reinterpret_cast<float*>(v[6]),
            in,in,out,1.f,0.f,nullptr,act);
        // tile==0 is explicitly global-scale only; a hybrid reader must
        // perform the channel correction after download, before consumption.
        if(rc || !tile) return rc;
        const auto *fac=reinterpret_cast<const float*>(v[slot+1]+4352);
        for(int64_t row=0;row<m && !rc;row+=tile) {
            const int64_t len=(m-row<tile ? m-row : tile)*out;
            if(!(rc=api::cast<H,float>(ctx,dst+row*out,fp(0),len)))
                rc=api::mul<float>(ctx,fp(0),fac,fp(1),len);
            if(!rc) rc=api::cast<float,H>(ctx,fp(1),dst+row*out,len);
        }
        return rc;
    };
    if(!chain) return project(1,x,y,n,k);
    const auto *one=reinterpret_cast<const float*>(v[5]);
    const auto *neg=reinterpret_cast<const float*>(v[5]+pitch(4*tile*n));
    const int64_t len=m*n;
    const std::vector<int64_t> shape{m,2*n}, lo{0,0}, mid{0,n}, edge{m,n};
    int rc=project(1,x,hp(0),2*n,k);
    if(!rc) rc=api::cast<H,float>(ctx,hp(0),fp(0),len*2);
    if(!rc) rc=api::slice<float>(ctx,fp(0),fp(1),shape,lo,edge);
    if(!rc) rc=api::slice<float>(ctx,fp(0),fp(2),shape,mid,shape);
    // Round silu to half before multiplying the up projection. Swish and
    // a single final cast do not have the same rounding contract.
    if(!rc) rc=api::mul<float>(ctx,fp(1),neg,fp(3),len);
    if(!rc) rc=api::exp<float>(ctx,fp(3),fp(0),len);
    if(!rc) rc=api::add<float>(ctx,fp(0),one,fp(3),len);
    if(!rc) rc=api::div<float>(ctx,fp(1),fp(3),fp(0),len);
    if(!rc) rc=api::cast<float,H>(ctx,fp(0),hp(1),len);
    if(!rc) rc=api::cast<H,float>(ctx,hp(1),fp(1),len);
    if(!rc) rc=api::mul<float>(ctx,fp(1),fp(2),fp(3),len);
    if(!rc) rc=api::cast<float,H>(ctx,fp(3),hp(1),len);
    return rc ? rc : project(3,hp(1),y,k,n);
}
