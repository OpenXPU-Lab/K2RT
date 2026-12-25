// SPDX-License-Identifier: Apache-2.0
namespace kunlun{
using CommonQ4Weight=Weight;
struct Counts {size_t handoffs=0;} cnt;
auto common_q4_counts56(){return cnt;}
size_t common_q4_duo56_count(){return 0;}
struct CommonQ4Workspace{
    struct {size_t calls=0;} st;
    struct {size_t prepare_calls=0,prepared_matmuls=0,prepared_chunks=0,rejected_calls=0;} act;
    int failure=0;
    auto statistics()const{return st;}
    auto activation_statistics()const{return act;}
};
bool common_q4_first56(CommonQ4Workspace& w,int,void*,const Weight&,const void*,int m,uint64_t generation,CommonQ4ActivationLease& l){
    ++cnt.handoffs;++w.st.calls;l.rows=m;l.stamp=generation;return true;
}
bool common_q4_duo56(CommonQ4Workspace&,int,void*,void*,const Weight&,const Weight&,
      CommonQ4ActivationLease*,const void*,uint64_t){std::abort();}
bool common_q4_matmul_shared(CommonQ4Workspace& w,int,void*,const Weight&,CommonQ4ActivationLease&,uint64_t){
    ++w.st.calls;++w.act.prepared_matmuls;
    if(w.failure!=2)++w.act.prepared_chunks;
    return w.failure!=1;
}
}
void check(int rc){assert(!rc);}
// VALID
// TICKET
struct ScratchRoot{
    struct {uint64_t address,bytes;} range;
    uint64_t logical;bool published;
};
constexpr int guard_bytes=256;
struct k2rt_dense_q4{
    Ticket57 ticket;
    bool arena=false,device_only=true;
    std::vector<ScratchRoot> roots;
    std::vector<int> weights;
    kunlun::CommonQ4Workspace *workspace=nullptr;
    struct {int failed=0,submissions=0;} info;
};
auto find_root(k2rt_dense_q4* ctx,k2rt_dense_root_v1 token){
    return token.owner==3 && token.id==7?ctx->roots.begin():ctx->roots.end();
}
bool owns(k2rt_dense_q4* c){return c;}
int live(k2rt_dense_q4* c){return c->info.failed;}
int failure(k2rt_dense_q4* c,int rc){return c->info.failed=rc;}
template<class F> int controlled(F f,k2rt_dense_q4*){return f();}
bool on(const char*){return false;}
// INTERVAL
#include "group56.inc"
