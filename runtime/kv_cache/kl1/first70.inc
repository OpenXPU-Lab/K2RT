// SPDX-License-Identifier: Apache-2.0
// Fixture only. Tensors used by the CPU math stay F32 / raw Q4_0. These
// buffers represent identity, sizes and lifetime, never encoded arithmetic.
namespace kunlun {
void CommonQ4ActivationLease::reset() noexcept {
    if (ws && captured) {
        ws->mock70()={};
        if (fault66!=13) ++ws->mock66().invalidations;
    }
    ws=nullptr;
    input=nullptr;
    captured=false;
    generation=initial_calls=calls=rows=0;
    values.clear();
    scales.clear();
}

bool common_q4_first56(CommonQ4Workspace &ws,int pd,void *y,const CommonQ4Weight &w,
                       const void *x,int m,uint64_t gen,CommonQ4ActivationLease &lease) {
    const auto info=w.info();
    if (pd || !x || !y || !gen || lease.ws || ws.quantization().values ||
        ((uintptr_t(x)|uintptr_t(y))%64) || m<1 || m>129 ||
        info.k!=2048 || (info.n!=2048 && info.n!=5632 && info.n!=6144) ||
        !w.generation() || !w.v7_ready()) return false;
    if (fault66==7) throw std::bad_alloc();
    if (fault66==1 || fault66==2) return false;
    const size_t qb=m==1 ? 2304 : size_t(m)*4096;
    const size_t sb=m==1 ? 512 : ((size_t(m)*8+64+255)&~size_t(255));
    lease.values.resize(qb/sizeof(uint32_t));
    lease.scales.resize(sb/sizeof(uint32_t));
    lease.initial_calls=ws.statistics().calls;
    // This call is also the only first projection in the arithmetic fixture.
    common_q4_matmul(ws,pd,y,w,x,m,InputType::f32);
    if (m==1) ++events66.m1;
    else ++events66.pp;
    if (fault66!=6) ++events66.done;
    if (fault66==11 || ws.statistics().calls-lease.initial_calls!=1) return false;
    lease.ws=&ws;
    lease.captured=true;
    lease.calls=1;
    lease.input=x;
    lease.generation=fault66==5 ? 0 : gen;
    lease.rows=m;
    ws.mock70()={lease.values.data(),lease.scales.data(),m,2048,m==1?1:2};
    if (fault66!=8) ++events66.handoffs;
    return true;
}
} // namespace kunlun
