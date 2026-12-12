int move_tensor(Context *id,ID source,uint32_t policy,ID *out,k2rt_move_receipt_v1 *record) {
    return checked([&]{
        REQUIRE(out && record,K2RT_INVALID);
        auto& c=context(id);
        const auto& tensor=c.get(source);
        REQUIRE(tensor.storage->ready,K2RT_INVALID);
        REQUIRE(tensor.dense(),K2RT_UNSUPPORTED);
        const auto s=tensor.info;
        const Pair parts=c.plan(s.rows,s.cols,policy);
        const auto start=std::chrono::steady_clock::now();
        auto ns=[](auto t){return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-t).count());};
        ID dest=0;
        k2rt_move_receipt_v1 result{};
        const auto before=c.stats;
        c.allocate(s.rows,s.cols,parts,&dest);
        try {
            const auto d=c.get(dest).info;
            for(unsigned p=0;p<2;++p) {
                uint64_t row=d.row0[p],stop=row+d.local_rows[p];
                while(row<stop) {
                    const auto covers=[&](unsigned physical){
                        return s.row0[physical]<=row && row<s.row0[physical]+s.local_rows[physical];};
                    unsigned from=covers(p)?p:1-p;
                    REQUIRE(covers(from),K2RT_INVALID);
                    uint64_t end=std::min(stop,s.row0[from]+s.local_rows[from]);
                    uint64_t bytes=(end-row)*s.cols*4;
                    uint64_t so=(s.local_offset[from]+(row-s.row0[from])*s.cols)*4;
                    uint64_t dst=(row-d.row0[p])*s.cols*4;
                    if(from==p) {
                        auto& t=c.box(p).task;
                        t.bytes=bytes;t.nodes[0]={};
                        t.nodes[0].id[0]=s.storage;t.nodes[0].id[2]=dest;
                        t.nodes[0].offset[0]=so;t.nodes[0].offset[1]=dst;
                        c.request(1u<<p,copy_region);
                        result.local_d2d[p]+=bytes;
                    }else{
                        for(uint64_t offset=0;offset<bytes;offset+=chunk) {
                            const auto len=std::min(bytes-offset,uint64_t(chunk));
                            auto& src_box=c.box(from); auto& dst_box=c.box(p);
                            src_box.task.storage=s.storage;src_box.task.offset=so+offset;src_box.task.bytes=len;
                            c.request(1u<<from,read_chunk);
                            auto t=std::chrono::steady_clock::now();
                            std::memcpy(dst_box.data,src_box.data,len);
                            result.host_memcpy_ns+=ns(t);
                            dst_box.task.storage=dest;dst_box.task.offset=dst+offset;dst_box.task.bytes=len;
                            c.request(1u<<p,write_chunk);
                            result.staged[from]+=len;++result.stage_chunks[from];
                        }
                    }
                    row=end;
                }
            }
            c.get(dest).storage->ready=true;
        }catch(...){
            // The card owns a partially submitted destination until close if
            // either worker could be in an ambiguous state.
            if(!c.stats.failed && release(id,&dest)!=K2RT_OK)c.stats.failed=1;
            throw;
        }
        for(unsigned p=0;p<2;++p){
            result.h2d_ns[p]=c.stats.pd[p].h2d_ns-before.pd[p].h2d_ns;
            result.d2h_ns[p]=c.stats.pd[p].d2h_ns-before.pd[p].d2h_ns;
        }
        result.wall_ns=ns(start); *record=result; *out=dest;
    });
}
