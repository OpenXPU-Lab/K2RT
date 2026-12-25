// SPDX-License-Identifier: Apache-2.0
// The stack borrows the Block implementation and the same owner lock. The
// public KV table cannot begin, cancel or commit a partial stack execution.
namespace k2rt62 {
using namespace k2rt61;
using Final=k2rt_stack_norm_v1;
using StackPlan=k2rt_stack_plan_v1;
using Region=k2rt_block_region_v1;

static int stack_plan(const Config60 *cfg,const Layer *layers,uint32_t count,
                      const Final *last,StackPlan *out) {
    if (!out || !last || last->width!=width || !std::isfinite(last->eps) ||
        last->eps<=0) return K2RT_INVALID;
    StackPlan p{};
    int rc=block_plan(cfg,layers,count,&p.block);
    if (rc) return rc;
    p.private_bytes=p.block.private_bytes+row;
    p.scratch_bytes=p.block.scratch_bytes+2*p.block.h;
    if ((rc=root_plan(p.private_bytes,&p.private_reserved)) ||
        (rc=root_plan(p.scratch_bytes,&p.scratch_reserved))) return rc;
    *out=p;
    return K2RT_OK;
}

static int stack_open(k2rt_dense_q4 *ctx,const Config60 *cfg,const Layer *layers,
                      uint32_t count,const Final *last,Cursor60 *cursor) {
    StackPlan p{};
    int rc=stack_plan(cfg,layers,count,last,&p);
    if (rc) return rc;
    return open_impl61(ctx,cfg,layers,count,cursor,last);
}

#include "program66.inc"
#include "io71.inc"

static int run_impl(k2rt_dense_q4 *ctx,Cursor60 *cursor,const k2rt_stack_request_v1 *request,
                     k2rt_stack_progress_v1 *progress,Observation &observation,IOTransfer *io=nullptr) {
    if (!progress) return K2RT_INVALID;
    *progress={};
    if (!cursor || !request) return K2RT_INVALID;
    const auto r=*request;
    return controlled([&]() -> int {
        int rc=kv60_access(ctx,cursor);
        if (rc) return rc;
        auto &s=ctx->kv60;
        const auto &c=s.config;
        const auto &p=s.block_plan;
        if (s.output_eps<=0 || s.blocks.size()!=c.layers || s.roles.size()!=c.layers ||
            r.bytes!=sizeof(r) || cursor->pending || cursor->next_layer ||
            cursor->revision>UINT64_MAX-2-c.layers ||
            r.position!=cursor->committed || !r.rows || r.rows>c.max_rows ||
            r.position>=c.capacity || r.rows>c.capacity-r.position ||
            r.model_epoch!=c.model_epoch || r.selection>K2RT_STACK_NONE) return K2RT_INVALID;
        if (!ops_policy() || !k2rt60::activation_policy()) return K2RT_UNSUPPORTED;
        const bool last=r.selection==K2RT_STACK_LAST;
        const unsigned n=r.selection==K2RT_STACK_NONE ? 0u : (last?1u:r.rows);
        const uint64_t bytes=p.scratch_bytes+2*p.h;
        Span x{},work{},y{},gamma{};
        DeviceInterval ix{},iw{},iy{};
        if ((rc=region(ctx,r.x,row*r.rows,x,ix)) ||
            (rc=region(ctx,r.scratch,bytes,work,iw))) return rc;
        if (overlaps(ix,iw)) return K2RT_INVALID;
        const uint64_t output=p.scratch_bytes+p.h*((c.layers-1)&1u);
        if (n) {
            if ((rc=region(ctx,r.y,row*n,y,iy))) return rc;
            if (overlaps(ix,iy) || overlaps(iw,iy)) return K2RT_INVALID;
            KVScope60 access(s);
            if ((rc=root_view_impl(ctx,&s.root,p.private_bytes,row,&gamma))) return rc;
            if (!can_norm(ptr(y),ptr(work),ptr(work,output),ptr(gamma),width,n,s.output_eps))
                return K2RT_INVALID;
        } else if (r.y.root.owner || r.y.root.id || r.y.offset) return K2RT_INVALID;
        // Resolve every pinned projection again before issuing the first
        // command. A bad binding in a late layer must reject this whole call.
        for (const auto &l:s.blocks) {
            Weight head[3]{},tail[4]{};
            if ((rc=k2rt60::resolve_layer(ctx,c,l.attention,head)) ||
                (rc=resolve(ctx,l,tail))) return rc;
        }
        if ((rc=observation.start(ctx,*cursor))) return rc;
        auto &d=*progress;
        // The host copy cannot precede a role, span, cursor or group preflight.
        // Staging allocation failure here is still a no-transfer rejection.
        if (io && (rc=io->prepare(ctx,r.rows,n))) return rc;
        try {
            if (io && (rc=io->upload(ctx,x))) return rc;
            if ((rc=kv60_transition(ctx,cursor,KVAction60::Begin,r.position,r.rows,true)))
                return io?kv60_fail(ctx,rc):rc;
            d.started=1;
            Region src=r.x;
            for (uint32_t i=0;i<c.layers;++i) {
                Region dst=r.scratch;
                dst.offset+=p.scratch_bytes+p.h*(i&1u);
                const bool select=last && i+1==c.layers;
                Request b{sizeof(b),i,r.position,r.rows,
                          uint32_t(select?K2RT_BLOCK_LAST_ROW:K2RT_BLOCK_ALL_ROWS),0,
                          r.model_epoch,src,r.scratch,dst};
                Progress part{};
                rc=block_run_impl(ctx,cursor,&b,&part,true,observation.mask);
                d.projections+=part.projections;
                d.norms+=part.norms;
                d.residuals+=part.residuals;
                d.swiglu+=part.swiglu;
                if (rc) {
                    (void)observation.snapshot(ctx);
                    return kv60_fail(ctx,rc);
                }
                if (!part.complete || !part.attention.layer || part.attention.dense!=3 ||
                    part.attention.rope!=2 || part.projections!=7 ||
                    part.norms!=2 || part.swiglu!=1 || part.residuals!=2 ||
                    part.output_rows!=(select?1:r.rows) || cursor->next_layer!=i+1)
                    return kv60_fail(ctx,K2RT_FAILED);
                ++d.layers;
                src=dst;
            }
            if (!observation.snapshot(ctx)) return kv60_fail(ctx,K2RT_FAILED);
            if (n) {
                if (!ctx->flash59_kernel || !norm(*ctx->flash59_kernel,ptr(y),ptr(work),
                     ptr(work,output),ptr(gamma),width,n,s.output_eps))
                    return kv60_fail(ctx,K2RT_BACKEND);
                d.final_norm=1;
            }
            if ((rc=kv60_transition(ctx,cursor,KVAction60::Commit,0,0,true)))
                return kv60_fail(ctx,rc);
            d.output_rows=n;
            d.committed=1;
            return io?io->publish(ctx,y):K2RT_OK;
        } catch (const std::bad_alloc &) { return kv60_fail(ctx,K2RT_NOMEM); }
          catch (...) { return kv60_fail(ctx,K2RT_BACKEND); }
    });
}

static int stack_run(k2rt_dense_q4 *ctx,Cursor60 *cursor,const k2rt_stack_request_v1 *request,
                     k2rt_stack_progress_v1 *progress) {
    Observation plain{};
    return run_impl(ctx,cursor,request,progress,plain);
}

#ifdef K2RT_STACK_GROUP66
static int program_impl(k2rt_dense_q4 *ctx,Cursor60 *cursor,const Program *request,Report *report,
                        IOTransfer *io) {
    if (!report) return K2RT_INVALID;
    *report={};
    if (!request) return K2RT_INVALID;
    const auto p=*request;
    Observation plan{};
    plan.request=&p;
    plan.report=report;
    return run_impl(ctx,cursor,&p.request,&report->progress,plan,io);
}

static int run_program(k2rt_dense_q4 *ctx,Cursor60 *cursor,const Program *request,Report *report) {
    return program_impl(ctx,cursor,request,report,nullptr);
}
#endif
#if defined(K2RT_STACK_CAPTURE69) && K2RT_STACK_CAPTURE69
// The outer lock covers installing the requested subset, running the
// existing 1.1 owner, exporting counter deltas and clearing the mask.
// No state may escape into a legacy run. The nested lock is recursive.
static int capture_impl(k2rt_dense_q4 *ctx,Cursor60 *cursor,const k2rt_stack_capture_v1 *request,
                        k2rt_stack_capture_report_v1 *report,IOTransfer *io) {
    if (!report) return K2RT_INVALID;
    const auto r=request?*request:k2rt_stack_capture_v1{};
    *report={};
    if (!request || r.bytes!=sizeof(r) || (r.capture_mask&~15u) ||
        (r.capture_mask&~r.program.mask)) return K2RT_INVALID;
    return controlled([&]() -> int {
        const int status=kv60_access(ctx,cursor);
        if (status) return status;
        auto &s=ctx->group66;
        if (s.capture69 || s.busy) return K2RT_BUSY;
        struct Restore {
            uint32_t &mask;
            ~Restore() { mask=0; }
        } guard{s.capture69};
        uint64_t before[4]{};
        for (unsigned i=0;i<4;++i) before[i]=s.captured69[i/2][i%2];
        s.capture69=r.capture_mask;
        const int rc=program_impl(ctx,cursor,&r.program,&report->base,io);
        for (unsigned i=0;i<4;++i)
            report->captured[i]=s.captured69[i/2][i%2]-before[i];
        return rc;
    });
}

static int run_capture(k2rt_dense_q4 *ctx,Cursor60 *cursor,
                       const k2rt_stack_capture_v1 *request,k2rt_stack_capture_report_v1 *report) {
    return capture_impl(ctx,cursor,request,report,nullptr);
}

static int run_io(k2rt_dense_q4 *ctx,Cursor60 *cursor,const HostIO *request,IOReport *report) {
    if (!IOTransfer::isolated(cursor,request,report)) return K2RT_INVALID;
    const auto r=*request;
    *report={};
    IOTransfer io{r,*report};
    return capture_impl(ctx,cursor,&r.execution,&report->execution,&io);
}
#endif
} // namespace k2rt62

extern "C" __attribute__((visibility("default")))
k2rt_status k2rt_stack_get_api(const k2rt_request *req,void *out,uint32_t *written) {
    if (written) *written=0;
    if (!req || !out || !written || req->reserved || req->minor_min>req->minor_max) return K2RT_INVALID;
#ifdef K2RT_STACK_GROUP66
#if defined(K2RT_STACK_CAPTURE69) && K2RT_STACK_CAPTURE69
    if (req->major==1 && req->minor_min<=3 && req->minor_max>=3 &&
        req->table_capacity>=sizeof(k2rt_stack_api_v1_3)) {
        constexpr k2rt_stack_api_v1_3 io{
            {{{1,3,sizeof(io),0,k2rt62::stack_plan,k2rt62::stack_open,k2rt62::stack_run},
               k2rt62::run_program},k2rt62::run_capture},k2rt62::run_io};
        std::memcpy(out,&io,sizeof(io));
        *written=sizeof(io);
        return K2RT_OK;
    }
    if (req->major==1 && req->minor_min<=2 && req->minor_max>=2 &&
        req->table_capacity>=sizeof(k2rt_stack_api_v1_2)) {
        constexpr k2rt_stack_api_v1_2 cap{
            {{1,2,sizeof(cap),0,k2rt62::stack_plan,k2rt62::stack_open,k2rt62::stack_run},
              k2rt62::run_program},k2rt62::run_capture};
        std::memcpy(out,&cap,sizeof(cap));
        *written=sizeof(cap);
        return K2RT_OK;
    }
#endif
    if (req->major==1 && req->minor_min<=1 && req->minor_max>=1 &&
        req->table_capacity>=sizeof(k2rt_stack_api_v1_1)) {
        constexpr k2rt_stack_api_v1_1 ext{
            {1,1,sizeof(ext),0,k2rt62::stack_plan,k2rt62::stack_open,k2rt62::stack_run},
            k2rt62::run_program};
        std::memcpy(out,&ext,sizeof(ext));
        *written=sizeof(ext);
        return K2RT_OK;
    }
#endif
    if (req->major!=1 || req->minor_min || req->table_capacity<sizeof(k2rt_stack_api_v1)) return K2RT_VERSION;
    constexpr k2rt_stack_api_v1 api{1,0,sizeof(api),0,k2rt62::stack_plan,k2rt62::stack_open,k2rt62::stack_run};
    std::memcpy(out,&api,sizeof(api));
    *written=sizeof(api);
    return K2RT_OK;
}
