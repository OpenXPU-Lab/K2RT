// Included in pipeline.cpp so the private card adapter remains a single TU.
static void place(Children &kids,const Request &req,k2rt_stage_state_v1 &s,
                  int gate,Job (&jobs)[2],const Host &host) {
    k2rt_card_plan_api_v1 api{};
    checked(k2rt_card_planner_v1(&api),"planner");
    s.generation=now();
    kids.spawn([&](int fd,unsigned pd){ rank(fd,pd,s.generation,gate,req); });
    k2rt_card_pd_v1 raw[2]{},usable[2]{};
    u64 spare[2]{};
    for(unsigned pd=0;pd<2;pd++) {
        Snapshot snap{};
        get(kids.fd[pd],snap);
        require(snap.pd.pd==pd && snap.pd.generation==s.generation && snap.used<=cap/page &&
                snap.pd.total_bytes==page*pages && snap.pd.free_bytes==(pages-snap.used)*page &&
                !std::memcmp(snap.pd.bdf,k2rt_admission::profile_bdf,13),"raw topology");
        raw[pd]=usable[pd]=snap.pd;
        spare[pd]=std::min(cap/page-snap.used,pages-snap.used-leave/page);
        // Conservative page-rounded estimate per full X + output allocation.
        usable[pd].free_bytes=(spare[pd]/514)*xb;
        usable[pd].largest_free=std::min(xb,usable[pd].free_bytes);
    }
    k2rt_card_info_v1 card{};
    checked(api.discover(raw,2,0,&card),"profile");
    require(card.card_count==1 && card.count==2,"logical card");
    unsigned n=s.tiles;
    bool fit=spare[0]>=514*n && spare[1]>=2;
    bool measured=req.sample_count==4 && calibrated(req.samples,n,host) &&
                  req.samples[3].gathered_ns<s.generation;
    s.calibrated=measured;
    bool pipe=req.mode==pipe_mode || (!req.mode && measured && fit && faster(req.samples));
    s.mode=pipe?pipe_mode:local;
    if(pipe) {
        require(fit,"pipeline capacity",K2RT_NOMEM);
        jobs[0]={0,n,pipe_mode,false};
        jobs[1]={0,n,pipe_mode,true};
    } else {
        checked(api.discover(usable,2,0,&card),"local topology");
        k2rt_card_row_plan_v1 p{};
        k2rt_card_rows_v1 q{n*xb,n*side,bytes,side,0,xb,2*guard,K2RT_CARD_SPLIT_M,0};
        int rc=api.plan_rows(&card,&q,&p);
        if(rc==K2RT_NOMEM || (n==1 && rc==K2RT_UNSUPPORTED)) {
            q.mode=K2RT_CARD_AUTO;
            rc=api.plan_rows(&card,&q,&p);
        }
        checked(rc,"local capacity");
        require(p.count>0 && p.count<=2 && p.generation==s.generation &&
                p.payload_bytes==n*payload && p.charged_bytes==n*xb,"local plan");
        u64 next=0;
        for(unsigned i=0;i<p.count;i++) {
            auto &v=p.shards[i];
            require(v.pd<2 && !jobs[v.pd].count && v.chunks && v.chunks<=n &&
                    v.row0==next && v.rows==v.chunks*side && v.chunk_bytes==xb &&
                    v.chunks*514<=spare[v.pd],"local shard");
            jobs[v.pd]={unsigned(next/side),unsigned(v.chunks),local,false};
            next+=v.rows;
        }
        require(next==n*side,"local coverage");
    }
    for(unsigned i=0;i<2;i++) put(kids.fd[i],jobs[i]);
    for(unsigned i=0;i<2;i++) {
        auto &o=s.owners[i];
        const auto &j=jobs[i];
        get(kids.fd[i],o);
        if(!j.count) continue;
        require(o.pd==i && o.pid==unsigned(kids.pids[i]) && o.allocations==j.allocations() &&
                o.h2d_bytes==j.sizes() && o.filled_ns>=s.generation &&
                !o.d2h_bytes && !o.launches && !o.frees &&
                o.initial_pages==pages-raw[i].free_bytes/page &&
                o.resident_pages>=o.initial_pages+j.min_pages() &&
                o.resident_pages<=cap/page,"READY owner");
    }
}
static void gather(Children &kids,const Job (&jobs)[2],Receipt &r,std::vector<float> &result) {
    auto &s=r.state;
    s.go_ns=now();
    for(unsigned i=0;i<2;i++) if(jobs[i].count) put(kids.fd[i],'G');
    auto receive=[&](unsigned pd,unsigned tile) {
        Packet p{};
        get(kids.fd[pd],p);
        auto &t=p.t;
        uint8_t digest[32];
        sha(p.data.data(),bytes,digest);
        require(t.tile==tile && t.consumer==pd && same(digest,t.output) &&
                t.read_ns>=s.go_ns && t.read_ns>=t.scale_wait_ns,"gather result");
        if(!s.audit) {
            require(t.submit_ns>=s.go_ns && t.submit_ns<=t.reduce_wait_ns &&
                    t.reduce_wait_ns<=t.scale_submit_ns && t.scale_submit_ns<=t.scale_wait_ns,
                    "node completion");
            std::copy_n(p.data.data(),side,result.data()+tile*side);
        }
        if(s.mode==pipe_mode) {
            require(!t.producer && t.slot==tile%2 && t.downloaded_ns>=t.reduce_wait_ns &&
                    t.forwarded_ns>=t.downloaded_ns && t.uploaded_ns>=t.forwarded_ns &&
                    (s.audit || t.scale_submit_ns>=t.uploaded_ns) &&
                    t.edge_d2h==bytes && t.edge_h2d==bytes,"pipeline edge");
        } else require(t.producer==pd && !t.edge_d2h && !t.edge_h2d,"local edge");
        t.delivered_ns=now();
        r.items[tile]=t;
    };
    if(s.mode==pipe_mode) {
        // Two credits permit reduce(t+1) while scale(t) is live. Recycle a
        // credit only after the previous output has actually been gathered.
        for(unsigned i=0;i<s.tiles;i++) {
            if(i>=2) {
                receive(1,i-2);
                put(kids.fd[0],i-2);
            }
            Packet p{};
            get(kids.fd[0],p);
            require(p.t.tile==i && p.t.submit_ns>=s.go_ns && p.t.downloaded_ns>=p.t.submit_ns,
                    "producer sequence");
            p.t.forwarded_ns=now();
            put(kids.fd[1],p);
        }
        receive(1,s.tiles-2);
        receive(1,s.tiles-1);
    } else {
        for(unsigned k=0;k<std::max(jobs[0].count,jobs[1].count);k++)
            for(unsigned pd=0;pd<2;pd++) if(k<jobs[pd].count) receive(pd,k+jobs[pd].first);
    }
    s.gathered_ns=now();
    for(unsigned i=0;i<2;i++) if(jobs[i].count) put(kids.fd[i],'R');
    for(unsigned i=0;i<2;i++) {
        const auto &j=jobs[i];
        if(!j.count) continue;
        Audits audit{};
        Owner o{};
        get(kids.fd[i],audit);
        get(kids.fd[i],o);
        auto &old=s.owners[i];
        require(old.pd==o.pd && old.pid==o.pid && old.initial_pages==o.initial_pages &&
                old.resident_pages==o.resident_pages && old.filled_ns==o.filled_ns &&
                o.allocations==old.allocations && o.frees==o.allocations &&
                o.h2d_bytes==j.sizes()+(j.sink?j.count*bytes:0) &&
                o.d2h_bytes==(j.sink?j.count*2*yb:j.sizes()+(j.source()?j.count*bytes:0)) &&
                o.guard_bytes_checked==j.count*(j.mode==local?1536:1024) &&
                o.launches==(s.audit?0:j.count*(j.mode==local?2:1)) &&
                (s.audit?(!o.first_submit_ns && !o.last_wait_ns):
                 (o.first_submit_ns>=s.go_ns && o.last_wait_ns<=s.gathered_ns &&
                  o.last_wait_ns>=o.first_submit_ns)) && o.checked_ns>=s.gathered_ns,"owner completion");
        old=o;
        if(!j.sink) for(unsigned k=0;k<j.count;k++) {
            require(same(audit[k].before,audit[k].after),"input digest");
            auto &t=r.items[j.first+k];
            std::memcpy(t.before,audit[k].before,32);
            std::memcpy(t.after,audit[k].after,32);
        }
    }
    require(kids.finish(),"worker exit");
    if(!s.audit) {
        auto &v=r.sample;
        v.mode=s.mode;
        v.tiles=s.tiles;
        v.objective=K2RT_STAGE_GATHER;
        v.transport=K2RT_CARD_HOST;
        v.go_ns=s.go_ns;
        v.gathered_ns=s.gathered_ns;
        uint8_t inputs[K2RT_STAGE_LIMIT][32]{};
        for(unsigned i=0;i<s.tiles;i++) {
            std::memcpy(inputs[i],r.items[i].before,32);
            v.edge_d2h+=r.items[i].edge_d2h;
            v.edge_h2d+=r.items[i].edge_h2d;
        }
        sha(inputs,s.tiles*32,v.inputs);
        sha(result.data(),result.size()*4,v.outputs);
        // The per-call host key is attached after the complete gather.
    }
}

static k2rt_status run(const Request *q,float *y,u64 nbytes,Receipt *out) noexcept {
    if(!q || !out) return K2RT_INVALID;
    const auto &g=q->graph;
    const auto &r=g.input;
    if(q->rank!=2 || q->transport!=K2RT_CARD_HOST || g.columns!=side ||
       g.dtype!=K2RT_REDUCE_GRAPH_F32 || g.count!=2 || g.axis!=1 ||
       g.ops[0]!=K2RT_REDUCE_GRAPH_SUM || g.ops[1]!=K2RT_REDUCE_GRAPH_SCALE ||
       g.scale!=graph.scale || g.bias!=graph.bias || (r.rows==side && q->mode==pipe_mode))
        return K2RT_UNSUPPORTED;
    if(r.ordinal || r.mode || r.reserved || r.gate || r.gate_data || !r.fill || r.audit_only>1 ||
       !r.rows || r.rows%side || r.rows>side*K2RT_STAGE_LIMIT || q->mode>pipe_mode ||
       (q->sample_count && (q->mode || r.audit_only || !q->samples || q->sample_count!=4)) ||
       (r.audit_only?(y || nbytes):(!y || nbytes!=r.rows*4))) return K2RT_INVALID;
    if(!single_threaded()) return K2RT_BUSY;
    try {
        std::vector<float> result(nbytes/4);
        Receipt tmp{};
        auto &s=tmp.state;
        s.tiles=r.rows/side;
        s.audit=r.audit_only;
        Job jobs[2]{};
        k2rt_admission::Gate admission;
        Children kids;
        // place() requires both discovered BDFs to match this profile.
        const Host host=inspect_host(k2rt_admission::profile_bdf);
        checked(admission.acquire(k2rt_admission::profile_bdf),"admission");
        place(kids,*q,s,admission.fd(),jobs,host);
        checked(admission.release(),"drop admission");
        if(q->gate) checked(q->gate(q->gate_data,&s),"residency gate");
        gather(kids,jobs,tmp,result);
        if(!s.audit && host.available) std::memcpy(tmp.sample.profile,host.digest,32);
        if(nbytes) std::memcpy(y,result.data(),nbytes);
        *out=tmp;
        return K2RT_OK;
    } catch(const Error &e) {
        std::fprintf(stderr,"pipeline %s rc=%d\n",e.where,e.rc);
        return e.rc<0?e.rc:K2RT_FAILED;
    } catch(...) { return K2RT_FAILED; }
}
} // namespace pipeline

extern "C" k2rt_status k2rt_stage_get_api(const k2rt_request *q,void *p,uint32_t *written) {
    if(!written) return K2RT_INVALID;
    *written=0;
    if(!p || !q || q->reserved || q->minor_min>q->minor_max) return K2RT_INVALID;
    k2rt_stage_api_v1 api{1,0,sizeof api,0,pipeline::run};
    if(q->major!=1 || q->minor_min || q->table_capacity<sizeof api) return K2RT_VERSION;
    std::memcpy(p,&api,sizeof api);
    *written=sizeof api;
    return K2RT_OK;
}
