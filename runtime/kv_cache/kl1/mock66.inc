// SPDX-License-Identifier: Apache-2.0
namespace kunlun {
thread_local unsigned fault66=0;
thread_local bool decline66=false;
static thread_local First56Counts events66{};
First56Counts common_q4_counts56() { return events66; }
const void *CommonQ4Weight::w8_scales_data() const { return impl_->scale66; }

bool CommonQ4ActivationLease::matches(int pd,int k,int m,InputType type,uint64_t gen) const {
    return ws && pd==0 && k==2048 && rows==m && type==InputType::f32 && gen && generation==gen;
}
CommonQ4ActivationChunk CommonQ4ActivationLease::chunk(size_t i) const {
    assert(!i && ws);
    return {fault66==9?input:values.data(),scales.data(),0,rows,rows,2048,rows==1?1:2,
            values.size()*4,scales.size()*4};
}
bool common_q4_prepare(CommonQ4Workspace &ws,int pd,const void *x,int k,int rows,InputType t,
                       uint64_t gen,CommonQ4ActivationLease &lease) {
    assert(!pd && x && k==2048 && rows>0 && rows<=129 && t==InputType::f32 && gen && !lease.ws);
    if (fault66==7) throw std::bad_alloc();
    if (fault66==1) return false;
    lease.values.resize(size_t(rows)*1024);
    lease.scales.resize(64+size_t(rows)*2);
    lease.ws=&ws;
    lease.input=x;
    lease.generation=fault66==5?0:gen;
    lease.rows=rows;
    ++ws.mock66().prepare_calls;
    if (rows==1) ++events66.m1;
    else ++events66.pp;
    if (fault66!=8) ++events66.ready;
    return true;
}
bool common_q4_matmul_shared(CommonQ4Workspace &ws,int pd,void *y,const CommonQ4Weight &w,
                             const CommonQ4ActivationLease &lease,uint64_t gen) {
    assert(lease.ws==&ws && lease.matches(pd,w.info().k,lease.rows,InputType::f32,gen));
    ++lease.calls;
    if (fault66==1+lease.calls) return false;
    // Retain the existing fixture's projection, observer and post-write failure injection.
    common_q4_matmul(ws,pd,y,w,lease.input,lease.rows,InputType::f32);
    ++ws.mock66().prepared_matmuls;
    if (!(fault66==10 && lease.calls==2)) ++ws.mock66().prepared_chunks;
    if (fault66!=6) ++events66.done;
    return true;
}
} // namespace kunlun
