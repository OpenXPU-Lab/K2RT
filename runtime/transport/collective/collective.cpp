#include "k2rt_collective.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <new>

namespace {
using ID=k2rt_tensor;
using Context=k2rt_tensor_context;
using Info=k2rt_tensor_info_v1;
using Stats=k2rt_tensor_stats_v1;
using Receipt=k2rt_collective_receipt_v1;
using Clock=std::chrono::steady_clock;

uint64_t elapsed(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
template<class T>
int load(T& api,decltype(k2rt_tensor_get_api)* get) {
    uint32_t written=0;
    const k2rt_request r{1,0,0,0,sizeof api};
    int rc=get(&r,&api,&written);
    if(rc) return rc;
    return written==sizeof api && api.bytes==written && api.major==1 && !api.minor &&
           !api.reserved ? K2RT_OK:K2RT_VERSION;
}
bool dense(const Info& x) {
    return (x.cols==1 || x.col_stride==1) && (x.rows==1 || x.row_stride==x.cols);
}
bool same_partition(const Info& a,const Info& b) {
    return a.placement==b.placement && a.rows==b.rows && a.cols==b.cols &&
           a.local_rows[0]==b.local_rows[0] && a.local_rows[1]==b.local_rows[1] &&
           a.row0[0]==b.row0[0] && a.row0[1]==b.row0[1];
}

#define CHECK(call) do { const int rc_=(call); if(rc_) return rc_; } while(0)
struct Request {
    Context *ctx;
    k2rt_tensor_api_v1 a{};
    k2rt_redistribute_api_v1 transport{};
    ID temporary[4]{}; // two redistributed contributions, sum, optional replica
    Stats entry{};
    Receipt receipt{};

    int drop(unsigned i) {
        return temporary[i] ? a.release(ctx,&temporary[i]):K2RT_OK;
    }
    int rollback(int error) {
        // No attempt to reuse storage after an ambiguous callback. The
        // retired owner holds all leases until its own drain/close path.
        for(int i=3;i>=0;i--) if(temporary[i]) {
            Stats s{};
            if(a.stats(ctx,&s) || s.failed) break;
            if(drop(i)) return K2RT_RELEASE;
        }
        return error;
    }
    int sample(Stats& s) {
        CHECK(a.stats(ctx,&s));
        if(s.failed) return K2RT_FAILED;
        for(int p=0;p<2;p++) {
            const auto& x=entry.pd[p];
            const auto& y=s.pd[p];
            if(x.pid!=y.pid || x.generation!=y.generation || x.stream!=y.stream ||
               y.capacity!=x.capacity || y.free_bytes>x.free_bytes) return K2RT_OWNER;
            receipt.extra_pool_bytes[p]=std::max(receipt.extra_pool_bytes[p],x.free_bytes-y.free_bytes);
        }
        return K2RT_OK;
    }
    int finish(unsigned result,ID *out,Receipt *record,Clock::time_point begin) {
        Stats final{};
        CHECK(sample(final));
        if(final.handles!=entry.handles+1 || final.storages!=entry.storages+1 ||
           final.graphs!=entry.graphs+1 || final.nodes!=entry.nodes+1) return K2RT_BACKEND;
        for(unsigned p=0;p<2;p++) {
            const auto& u=entry.pd[p];
            const auto& v=final.pd[p];
            uint64_t copies=0;
            for(const auto& ph:receipt.phase) {
                receipt.local_bytes[p]+=ph.local_d2d[p];
                receipt.h2d_bytes[p]+=ph.staged[1-p];
                receipt.d2h_bytes[p]+=ph.staged[p];
                receipt.h2d_calls[p]+=ph.stage_chunks[1-p];
                receipt.d2h_calls[p]+=ph.stage_chunks[p];
                copies+=ph.local_d2d[p]!=0;
            }
            receipt.stream_waits[p]=v.waits-u.waits;
            receipt.sdk_calls[p]=v.launches-u.launches;
            if(v.h2d_bytes-u.h2d_bytes!=receipt.h2d_bytes[p] ||
               v.d2h_bytes-u.d2h_bytes!=receipt.d2h_bytes[p] ||
               v.h2d_calls-u.h2d_calls!=receipt.h2d_calls[p] ||
               v.d2h_calls-u.d2h_calls!=receipt.d2h_calls[p] ||
               receipt.sdk_calls[p]!=copies+(receipt.local_rows[p]!=0) ||
               receipt.stream_waits[p]!=receipt.sdk_calls[p]) return K2RT_BACKEND;
        }
        receipt.wall_ns=elapsed(begin);
        *record=receipt;
        *out=temporary[result];
        temporary[result]=0;
        return K2RT_OK;
    }
    int run(uint32_t op,uint32_t dtype,ID x,ID w,ID *out,Receipt *record) {
        auto begin=Clock::now();
        const bool gather=op==K2RT_COLLECTIVE_ALL_REDUCE_SUM;
        if(dtype!=K2RT_COLLECTIVE_F32 || (!gather && op!=K2RT_COLLECTIVE_REDUCE_SCATTER_SUM))
            return K2RT_UNSUPPORTED;
        if(!ctx || !x || !w || x==w || !out || !record) return K2RT_INVALID;
        auto i=reinterpret_cast<uintptr_t>(out), j=reinterpret_cast<uintptr_t>(record);
        if((i>=j?i-j<sizeof *record:j-i<sizeof *out) || *out) return K2RT_INVALID;
        CHECK(load(a,k2rt_tensor_get_api));
        CHECK(load(transport,k2rt_redistribute_get_api));
        CHECK(a.stats(ctx,&entry));
        if(entry.failed) return K2RT_FAILED;
        Info input[2]{};
        CHECK(a.info(ctx,x,&input[0]));
        CHECK(a.info(ctx,w,&input[1]));
        if(input[0].storage==input[1].storage || input[0].rows!=input[1].rows ||
           input[0].cols!=input[1].cols) return K2RT_INVALID;
        const uint64_t rows=input[0].rows,cols=input[0].cols;
        if(!rows || !cols || rows>uint64_t(INT32_MAX)/cols) return K2RT_INVALID;
        if(rows==1 && !gather) return K2RT_UNSUPPORTED;
        receipt.operation=op;
        receipt.dtype=dtype;
        receipt.transport=K2RT_COLLECTIVE_HOST_STAGING;
        receipt.rows=rows; receipt.cols=cols;
        for(unsigned p=0;p<2;p++) {
            auto& t=input[p];
            if(!t.initialized || t.placement!=p+1 || t.local_rows[p]!=rows || t.local_rows[1-p])
                return K2RT_INVALID;
            if(!dense(t)) return K2RT_UNSUPPORTED;
            if(!entry.pd[p].pid || entry.pd[0].pid==entry.pd[1].pid) return K2RT_OWNER;
            receipt.pid[p]=entry.pd[p].pid;
            // A lower bound only. Fragmentation and changed row intervals
            // are checked against real grants, with rollback on any miss.
            if(gather && entry.pd[p].largest_free<rows*cols*4) return K2RT_NOMEM;
        }
        ID left=x;
        Info lhs=input[0],rhs{};
        if(rows>1) {
            CHECK(transport.move(ctx,x,K2RT_TENSOR_ROWS,&temporary[0],&receipt.phase[0]));
            left=temporary[0];
            CHECK(a.info(ctx,left,&lhs));
            if(!lhs.local_rows[0] || !lhs.local_rows[1] ||
               lhs.local_rows[0]+lhs.local_rows[1]!=rows || lhs.row0[0] ||
               lhs.row0[1]!=lhs.local_rows[0]) return K2RT_BACKEND;
        }
        CHECK(transport.move(ctx,w,rows==1?K2RT_TENSOR_PD0:K2RT_TENSOR_ROWS,
                             &temporary[1],&receipt.phase[1]));
        CHECK(a.info(ctx,temporary[1],&rhs));
        if(!same_partition(lhs,rhs)) return K2RT_NOMEM;
        CHECK(a.like(ctx,left,cols,&temporary[2]));
        Info sum{};
        CHECK(a.info(ctx,temporary[2],&sum));
        if(!same_partition(lhs,sum) || !lhs.initialized || !rhs.initialized || sum.initialized)
            return K2RT_BACKEND;
        Stats before{},after{};
        CHECK(sample(before));
        const k2rt_tensor_node_v1 node{K2RT_TENSOR_ADD,0,left,temporary[1],temporary[2],0,0};
        auto start=Clock::now();
        CHECK(a.graph(ctx,&node,1));
        receipt.add_wall_ns=elapsed(start);
        CHECK(sample(after));
        for(unsigned p=0;p<2;p++) {
            auto& u=before.pd[p];auto& v=after.pd[p];
            if(u.h2d_bytes!=v.h2d_bytes || u.d2h_bytes!=v.d2h_bytes ||
               v.launches-u.launches!=(lhs.local_rows[p]!=0) ||
               v.waits-u.waits!=(lhs.local_rows[p]!=0)) return K2RT_BACKEND;
            receipt.row0[p]=lhs.row0[p];
            receipt.local_rows[p]=lhs.local_rows[p];
            receipt.add_submit_ns[p]=v.submit_ns-u.submit_ns;
            receipt.add_wait_ns[p]=v.wait_ns-u.wait_ns;
        }
        CHECK(drop(1)); CHECK(drop(0));
        if(!gather) return finish(2,out,record,begin);
        CHECK(transport.move(ctx,temporary[2],K2RT_TENSOR_REPLICATE,
                             &temporary[3],&receipt.phase[2]));
        Stats gathered{};
        CHECK(sample(gathered));
        CHECK(drop(2));
        Info both{};
        CHECK(a.info(ctx,temporary[3],&both));
        if(!both.initialized || both.placement!=K2RT_TENSOR_REPLICATE ||
           both.local_rows[0]!=rows || both.local_rows[1]!=rows) return K2RT_BACKEND;
        return finish(3,out,record,begin);
    }
};
int reduce(Context *ctx,uint32_t op,uint32_t dtype,ID x,ID w,ID *out,Receipt *receipt) noexcept {
    Request request{ctx};
    int status=K2RT_BACKEND;
    try { status=request.run(op,dtype,x,w,out,receipt); }
    catch(const std::bad_alloc&) {status=K2RT_NOMEM;}
    catch(...) {status=K2RT_BACKEND;}
    return status?request.rollback(status):K2RT_OK;
}
}
extern "C" int k2rt_collective_get_api(const k2rt_request *req,void *out,uint32_t *written) {
    static const k2rt_collective_api_v1 api{1,0,sizeof api,0,reduce};
    if(!written)return K2RT_INVALID;
    *written=0;
    if(!req || !out || req->reserved || req->minor_min>req->minor_max) return K2RT_INVALID;
    if(req->major!=1 || req->minor_min || req->table_capacity<sizeof api) return K2RT_VERSION;
    std::memcpy(out,&api,sizeof api);
    *written=sizeof api;
    return K2RT_OK;
}
