        // Snapshot only immutable allocation facts. Both plans refer to the
        // same device workspace; only the opening thread can submit a plan.
        std::array<Pool,std::size(plan::pools)> frozen;
        std::copy_n(pools,frozen.size(),frozen.begin());
        auto checked=[&frozen](unsigned domain,size_t slot,uint64_t at,uint64_t bytes){
            check(slot<frozen.size() && bytes,"plan pool");
            const auto& p=frozen[slot];
            check(p.id && p.pd==domain && at<=p.size && bytes<=p.size-at,"plan range");
            return View{p.id,at,bytes};
        };
        auto make=[l,pd,rows,ids,&a,&checked](moe52::Ticket& ticket,size_t first){
            if(K2RT52_TRACE) ticket.begin=moe52::now();
            // PLAN_BODY
            ticket.first=first;
            ticket.rows=n;
            ticket.groups=groups;
            std::copy_n(group_counts,3,ticket.counts);
            moe52::compile(ticket,a.handles,a.endpoints,experts,route,work);
            if(K2RT52_TRACE) ticket.end=moe52::now();
        };
        if(K2RT52_OVERLAP && rows>16 && !cpu52) cpu52.reset(new CpuWorker);
        moe52::Ticket slots[2];
        make(slots[0],0);
        for(size_t first=0;first<rows;first+=16){
            const size_t i=(first/16)%2;
            const auto& current=slots[i];
            auto& next=slots[1-i];
            const auto n=current.rows,groups=current.groups;
            const auto* group_counts=current.counts;
            const bool more=first+16<rows;
            check(current.first==first && n==std::min<size_t>(16,rows-first),"plan sequence");
            moe52::Window window{};
            CpuWorker::Lease lease;
            if(K2RT52_OVERLAP && more){
                lease.arm(*cpu52,std::packaged_task<void()>([&make,&next,first]{make(next,first+16);}),window);
            }
            Moe45Result r{};
            const int status=moe52::run(s,pd,layer,current,x+first*model_width,coeff+first*8,
                result.data()+first*model_width,&r,more ? &window : nullptr);
            lease.settle();
