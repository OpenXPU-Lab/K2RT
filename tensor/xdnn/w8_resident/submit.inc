// Development-only extension of the existing checked XDNN stream.
static int k2rt_submit_residual(baidu::xpu::api::Context *ctx,
        const k2rt_tensor_pool_op_v1& d,const uint64_t *v) {
    namespace api=baidu::xpu::api;
    using H=::float16;
    using D=std::vector<int64_t>;
    const int64_t m=d.shape[0], k=d.shape[1], size=m*k;
    auto pitch=[](int64_t words){return ((4*words+255)&~int64_t(255))+4096;};
    auto *a=reinterpret_cast<float*>(v[6]);
    auto *b=reinterpret_cast<float*>(v[6]+pitch(size));
    int rc;
    if(d.op==K2RT_TENSOR_ADD_F16_F32) {
        if((rc=api::cast<H,float>(ctx,reinterpret_cast<const H*>(v[0]),a,size)))return rc;
        if((rc=api::cast<H,float>(ctx,reinterpret_cast<const H*>(v[1]),b,size)))return rc;
        return api::add<float>(ctx,a,b,reinterpret_cast<float*>(v[7]),size);
    }
    if(d.op!=K2RT_TENSOR_RMS_F32_F16)return K2RT_UNSUPPORTED;
    auto *sum=reinterpret_cast<const float*>(v[0]);
    auto *gamma=reinterpret_cast<const H*>(v[1]);
    auto *residual=reinterpret_cast<H*>(v[5]);
    auto *norm=reinterpret_cast<H*>(v[7]);
    const uint64_t weight=v[6]+2*pitch(size), rows=weight+pitch(k);
    auto *g=reinterpret_cast<float*>(weight);
    auto *r0=reinterpret_cast<float*>(rows);
    auto *r1=reinterpret_cast<float*>(rows+pitch(m));
    auto *inv=reinterpret_cast<float*>(rows+2*pitch(m));
    // Variance sees the pre-rounding sum. The numerator and next residual
    // both use the rounded half. No rsqrt approximation or folded gamma.
    if((rc=api::cast<float,H>(ctx,sum,residual,size)))return rc;
    if((rc=api::mul<float>(ctx,sum,sum,a,size)))return rc;
    if((rc=api::reduce_sum<float>(ctx,a,r0,D{m,k},D{1})))return rc;
    if((rc=api::scale<float>(ctx,r0,r1,m,true,1.f/float(k),d.params[0])))return rc;
    if((rc=api::sqrt<float>(ctx,r1,r0,m)))return rc;
    if((rc=api::constant<float>(ctx,r1,m,1.f)))return rc;
    if((rc=api::div<float>(ctx,r1,r0,inv,m)))return rc;
    if((rc=api::cast<H,float>(ctx,residual,a,size)))return rc;
    if((rc=api::broadcast_mul<float>(ctx,a,inv,b,D{m,k},D{m,1})))return rc;
    if((rc=api::cast<H,float>(ctx,gamma,g,k)))return rc;
    if((rc=api::broadcast_mul<float>(ctx,b,g,a,D{m,k},D{1,k})))return rc;
    return api::cast<float,H>(ctx,a,norm,size);
}
