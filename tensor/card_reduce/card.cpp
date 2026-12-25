#include "internal/children.h"
namespace card {
static void place(const k2rt_reduce_request_v1 &req,Children &kids,k2rt_reduce_receipt_v1 &r,
                  Program program,int gate) {
    k2rt_card_plan_api_v1 planner{};
    checked(k2rt_card_planner_v1(&planner),"planner");
    k2rt_card_pd_v1 raw[2]{},usable[2]{};
    u64 gen=now();
    kids.spawn([&](int fd,unsigned pd){ worker(fd,pd,gen,req,program,gate); });
    for(unsigned i=0;i<2;i++) {
        Snapshot s{};
        get(kids.fd[i],s);
        require(s.pd.pd==i && s.pd.generation==gen && s.pd.total_bytes==pages*page &&
                s.used<=cap/page && s.pd.free_bytes==(pages-s.used)*page,"snapshot");
        raw[i]=usable[i]=s.pd;
        // Preserve the driver's total/free snapshot. Admission additionally
        // accounts for page rounding and the per-worker 64-tile limit.
        u64 safe=std::min(cap-s.used*page,s.pd.free_bytes-leave);
        usable[i].free_bytes=std::min(max_tiles,safe/(514*page))*program.bytes();
        usable[i].largest_free=std::min(xb,usable[i].free_bytes);
    }
    checked(planner.discover(raw,2,req.ordinal,&r.original),"original topology");
    require(!std::memcmp(raw[0].bdf,k2rt_admission::profile_bdf,13),"admitted BDF",K2RT_OWNER);
    checked(planner.discover(usable,2,req.ordinal,&r.admissible),"budget topology");
    require(r.original.card_count==1 && r.original.count==2 && r.admissible.count==2,"card profile");
    u64 n=req.rows/side;
    u64 reserve=std::min(max_tiles,req.mode==K2RT_CARD_AUTO?n:(n+1)/2)*program.output_bytes();
    k2rt_card_rows_v1 q{n*xb+2*reserve,req.rows,side*4,side,reserve,xb,2*guard,req.mode,0};
    auto &plan=r.plan;
    checked(planner.plan_rows(&r.admissible,&q,&plan),"plan_rows");
    require(plan.count>=1 && plan.count<=2 && plan.payload_bytes==n*payload &&
            plan.generation==gen && plan.charged_bytes==n*xb+plan.count*reserve &&
            plan.ordinal==req.ordinal && !std::memcmp(plan.bdf,raw[0].bdf,13),"plan totals");
    k2rt_card_row_shard_v1 jobs[2]{};
    u64 next=0;
    for(unsigned i=0;i<plan.count;i++) {
        const auto &s=plan.shards[i];
        require(s.pd<2 && !jobs[s.pd].chunks && s.row0==next && s.chunks &&
                s.chunks<=max_tiles && s.rows==s.chunks*side && s.chunk_rows==side &&
                s.chunk_bytes==xb && s.charged_bytes==s.chunks*xb+reserve &&
                s.charged_bytes>=s.chunks*program.bytes() &&
                s.charged_bytes<=usable[s.pd].free_bytes,"shard bounds");
        jobs[s.pd]=s;
        next+=s.rows;
    }
    require(next==req.rows,"complete tensor");
    for(unsigned i=0;i<2;i++) put(kids.fd[i],jobs[i]);
    for(unsigned i=0;i<2;i++) if(!jobs[i].chunks) {
        char idle=0;
        get(kids.fd[i],idle);
        require(idle=='I',"inactive admission");
    }
}
static k2rt_status execute(const k2rt_reduce_request_v1 *in,float *y,u64 bytes,
                           k2rt_reduce_receipt_v1 *receipt,Program program,
                           k2rt_reduce_edge_v1 *edges) noexcept {
    if(!in || !receipt || in->ordinal || in->reserved || in->audit_only>1 ||
       !in->fill || (in->mode!=K2RT_CARD_AUTO && in->mode!=K2RT_CARD_SPLIT_M) ||
       !in->rows || in->rows%side || in->rows>128*side ||
       (in->audit_only?(y || bytes):(!y || bytes!=in->rows*4))) return K2RT_INVALID;
    if(!single_threaded()) return K2RT_BUSY;
    try {
        const auto req=*in;
        std::vector<float> result(bytes/4);
        k2rt_admission::Gate admission;
        Children kids;
        k2rt_reduce_receipt_v1 r{};
        k2rt_reduce_edge_v1 checked_edges[128]{};
        int rc=admission.acquire(k2rt_admission::profile_bdf);
        if(rc) return rc;
        place(req,kids,r,program,admission.fd());
        const auto &p=r.plan;
        auto channel=[&](unsigned i){return kids.fd[p.shards[i].pd];};
        for(unsigned i=0;i<p.count;i++) {
            auto &o=r.owners[i];
            get(channel(i),o);
            const auto &s=p.shards[i];
            require(o.pd==s.pd && o.pid==unsigned(kids.pids[s.pd]) &&
                    o.allocations==2*s.chunks && !o.frees && !o.launches &&
                    o.h2d_bytes==s.chunks*program.bytes() && o.filled_ns &&
                    o.resident_pages>=o.initial_pages+512*s.chunks &&
                    o.resident_pages<=cap/page,"ready state");
        }
        checked(admission.release(),"release admission");
        if(req.gate) checked(req.gate(req.gate_data,&r),"residency gate");
        r.go_ns=now();
        for(unsigned i=0;i<p.count;i++) put(channel(i),'G');
        for(unsigned i=0;i<p.count;i++) {
            char done=0;
            get(channel(i),done);
            require(done=='D',"compute barrier");
        }
        for(unsigned i=0;i<p.count;i++) put(channel(i),'R');
        for(unsigned i=0;i<p.count;i++) {
            Report report{};
            get(channel(i),report);
            const auto &s=p.shards[i];
            const auto &o=report.owner;
            const auto &before=r.owners[i];
            require(o.pd==before.pd && o.pid==before.pid && o.allocations==before.allocations &&
                    o.resident_pages==before.resident_pages && o.filled_ns==before.filled_ns &&
                    o.filled_ns<=r.go_ns && o.checked_ns>=r.go_ns && o.frees==o.allocations &&
                    o.d2h_bytes==o.h2d_bytes && o.h2d_bytes==program.bytes()*s.chunks &&
                    o.guard_bytes_checked==2*(1+program.vectors())*guard*s.chunks &&
                    (req.audit_only?(!o.launches && !o.first_submit_ns && !o.last_wait_ns):
                     (o.launches==s.chunks*program.vectors() && o.first_submit_ns>=r.go_ns &&
                      o.last_wait_ns>=o.first_submit_ns && o.checked_ns>=o.last_wait_ns)),
                    "worker receipt");
            if(!req.audit_only) transfer(channel(i),result.data()+s.row0,s.rows*4,false);
            for(unsigned j=0;j<s.chunks;j++) {
                const auto &t=report.tiles[j];
                require(t.row0==s.row0+j*side && !std::memcmp(t.before,t.after,32),"tile receipt");
                if(!req.audit_only) {
                    uint8_t digest[32];
                    sha(result.data()+t.row0,side*4,digest);
                    require(!std::memcmp(digest,t.output,32),"gather digest");
                }
                if(program.affine) {
                    const auto &edge=report.edges[j];
                    require(!edge.inter_node_h2d_bytes && !edge.inter_node_d2h_bytes,
                            "inter-node transfer");
                    if(!req.audit_only) {
                        require(edge.reduce_wait_ns>=o.first_submit_ns &&
                                edge.scale_submit_ns>=edge.reduce_wait_ns &&
                                edge.scale_wait_ns>=edge.scale_submit_ns &&
                                edge.scale_wait_ns<=o.last_wait_ns,"device edge");
                    }
                    checked_edges[t.row0/side]=edge;
                }
                r.tiles[t.row0/side]=t;
            }
            r.owners[i]=o;
        }
        require(kids.finish(),"worker exits");
        if(bytes) std::memcpy(y,result.data(),bytes);
        *receipt=r;
        if(edges) std::copy_n(checked_edges,128,edges);
        return K2RT_OK;
    } catch(const Error &e) {
        std::fprintf(stderr,"logical reduce %s rc=%d\n",e.where,e.rc);
        return e.rc<0?e.rc:K2RT_FAILED;
    } catch(...) { return K2RT_FAILED; }
}
static k2rt_status reduce(const k2rt_reduce_request_v1 *in,float *y,u64 bytes,
                           k2rt_reduce_receipt_v1 *receipt) noexcept {
    return execute(in,y,bytes,receipt,{},nullptr);
}
static k2rt_status graph(const k2rt_reduce_graph_request_v1 *q,float *y,u64 bytes,
                          k2rt_reduce_graph_receipt_v1 *receipt) noexcept {
    if(!q || !receipt) return K2RT_INVALID;
    if(q->columns!=side || q->dtype!=K2RT_REDUCE_GRAPH_F32 || q->count!=2 ||
       q->axis!=1 || q->ops[0]!=K2RT_REDUCE_GRAPH_SUM || q->ops[1]!=K2RT_REDUCE_GRAPH_SCALE ||
       !std::isfinite(q->scale) || !std::isfinite(q->bias)) return K2RT_UNSUPPORTED;
    return execute(&q->input,y,bytes,&receipt->result,{true,q->scale,q->bias},receipt->edges);
}
}
extern "C" k2rt_status k2rt_card_reduce_get_api(const k2rt_request *q,void *p,uint32_t *written) {
    if(!written) return K2RT_INVALID;
    *written=0;
    if(!p || !q || q->reserved || q->minor_min>q->minor_max) return K2RT_INVALID;
    k2rt_card_reduce_api_v1 api{1,0,sizeof api,0,card::reduce};
    if(q->major!=1 || q->minor_min || q->table_capacity<sizeof api) return K2RT_VERSION;
    std::memcpy(p,&api,sizeof api);
    *written=sizeof api;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_reduce_graph_get_api(const k2rt_request *q,void *p,uint32_t *written) {
    if(!written) return K2RT_INVALID;
    *written=0;
    if(!p || !q || q->reserved || q->minor_min>q->minor_max) return K2RT_INVALID;
    k2rt_reduce_graph_api_v1 api{1,0,sizeof api,0,card::graph};
    if(q->major!=1 || q->minor_min || q->table_capacity<sizeof api) return K2RT_VERSION;
    std::memcpy(p,&api,sizeof api);
    *written=sizeof api;
    return K2RT_OK;
}
