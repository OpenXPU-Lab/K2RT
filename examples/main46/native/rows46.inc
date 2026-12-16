    // MAIN46. Reuse row zero and the immutable constants of the M1 route.
    struct RowPlan {
        uint64_t handles[11]{};
        Moe45View endpoints[8*20]{}, work[16*8]{};
        bool initialized=false;
    } rows_plan[2]{};

    static Moe45View as_row(View v){return {v.id,v.offset,v.bytes};}
    void layout46(unsigned pd,uint64_t off,const uint64_t *extra){
        static_assert(plan::resident_wsd && std::size(plan::layers)==17);
        static_assert(slot_bytes.size()==20 && gu_wsd_expert==1196032 && down_wsd_expert==598016);
        auto &a=rows_plan[pd];
        auto &k=kernels[pd];
        const uint64_t handles[]={k.encode,0,k.sdnn,k.fold,k.combine,k.group13,k.gu_fold43e,
                                  extra[0],extra[1],extra[2],extra[3]};
        for(size_t i=0;i<std::size(handles);++i){
            check(i==1 ? !handles[i] : handles[i] && handles[i]!=k.decode12,"rows handle");
            check(std::find(handles,handles+i,handles[i])==handles+i,"rows kernel alias");
            a.handles[i]=handles[i];
        }
        auto take=[&](uint64_t bytes){
            auto v=view(pd,plan::workspace[pd],off,bytes);
            off=(off+bytes+255)&~uint64_t(255);
            return as_row(v);
        };
        check(off==3528448,"M1 layout changed");
        for(unsigned r=0;r<8;++r) for(size_t i=0;i<slot_bytes.size();++i){
            if(i==size_t(Slot::gu_wsd) || i==size_t(Slot::down_wsd)) continue;
            const bool shared=i>=size_t(Slot::rom) && i<=size_t(Slot::sdnn_params);
            a.endpoints[r*20+i]=!r || shared ? as_row(views[pd][i]) : take(slot_bytes[i]);
        }
        constexpr unsigned widths[]={65536,1280,1048576,16384,16384,512,524288,32768};
        for(size_t j=0;j<std::size(a.work);++j) a.work[j]=take(widths[j%8]);
        check(off==54117888 && !a.initialized,"rows workspace");
        a.initialized=true;
        std::fprintf(stderr,"K46 workspace pd=%u end=%llu bytes=%llu\n",pd,U(off),
                     U(pools[plan::workspace[pd]].size));
    }
    void bind46(unsigned pd,uint64_t off){
        constexpr plan::Image images[]={
            {"gather.bin","k2rt_moe45_gather","623ec4278e0a8457b8326aebc3e3be4095d5f82b525db296d042f5cbd8d98b32",
                8960,16,12,{1,1,1,1,1,1,1,1,1,1,2,2}},
            {"mac43.bin","k2rt_hpc_iq_mac43","d7817674944cdeeda7af335a223e8340ba7fbb626250814364725c79f9b3bc5f",
                3072,1,5,{1,1,1,2,2}},
            {"foldm4.bin","k2rt_iq3s_fold43_m4","4d9e1ffc6e526ea25740036a9c31f2cca9e58742a722274c0120aab0bcd42704",
                5632,16,6,{1,1,1,1,2,2}},
            {"scatter.bin","k2rt_moe45_scatter","881aa2bab11dd5a2689808542534e4db2b59f647f4dfa7deadba814f0f29d258",
                4608,16,7,{1,1,1,1,1,2,2}},
        };
        uint64_t h[4]{};
        for(size_t i=0;i<4;++i) h[i]=bind_image(pd,images[i],i==1);
        layout46(pd,off,h);
    }

    int run_rows(unsigned layer,uint32_t rows,const int32_t *ids,const float *coeff,const float *x,float *y){
        const auto *l=std::find_if(std::begin(plan::layers),std::end(plan::layers),
            [layer](const auto &p){return p.id==layer;});
        check(ready && l!=std::end(plan::layers) && rows && ids && coeff && x && y,"rows request");
        const auto pd=l->pd;
        check(pd<2 && rows_plan[pd].initialized && std::fegetround()==FE_TONEAREST,"rows state");
        const auto &a=rows_plan[pd];
        // Validate every route before issuing the first command. X and H
        // recovery and code checks stay in the measured MOE46 dispatcher.
        for(size_t r=0;r<rows;++r){
            bool seen[256]{};
            double sum=0;
            for(size_t i=8*r;i<8*r+8;++i){
                const auto id=uint32_t(ids[i]);
                check(id<256 && !seen[id] && std::isfinite(coeff[i]) &&
                      coeff[i]>=0 && coeff[i]<=1,"rows route");
                seen[id]=true;
                sum+=coeff[i];
            }
            check(std::abs(sum-1)<=0x1p-19,"rows router sum");
        }
        // Keep y untouched on any later chunk failure.
        std::vector<float> result(size_t(rows)*model_width);
        for(size_t first=0;first<rows;first+=8){
            const unsigned n=unsigned(std::min<size_t>(8,rows-first));
            uint32_t route[64]{};
            Moe45View experts[128]{};
            unsigned hits[256]{}, groups=0;
            for(unsigned j=0;j<n*8;++j){
                const auto id=route[j]=uint32_t(ids[8*first+j]);
                check(id<256,"rows ID");
                if(++hits[id]%4==0) ++groups;
                const auto &g=l->src[0], &d=l->src[2];
                experts[2*j]=as_row(view(pd,g.slot,g.offset+id*gu_wsd_expert,gu_wsd_expert));
                experts[2*j+1]=as_row(view(pd,d.slot,d.offset+id*down_wsd_expert,down_wsd_expert));
            }
            Moe45Result r{};
            const int status=k2rt_moe45_run(s,pd,layer,K2RT_MOE45_B,n,groups,a.handles,
                a.endpoints,experts,route,a.work,x+first*model_width,coeff+first*8,
                result.data()+first*model_width,&r);
            const uint64_t launches=36*n-8*groups;
            const bool valid=status==K2RT_MOE45_OK && !r.owner_must_retire && !r.dispatch_status &&
                !r.pending_mask && !r.ambiguous_mask && !r.invalid_h_rows && r.wsd_hits==8*n &&
                r.launches==launches && r.launch_attempts==launches && r.waits==4 &&
                r.h_repair_h2d_bytes<=16384*n && r.h_repair_h2d_bytes%16384==0 &&
                bool(r.h_repair_h2d_bytes)==bool(r.h_zero_words) &&
                r.h2d_bytes==8256*n+r.h_repair_h2d_bytes && r.d2h_bytes==60736*n;
            std::fprintf(stderr,"K46 batch layer=%u pd=%u rows=%u groups=%u launches=%llu waits=%llu status=%d "
                "first=%zu ns=%llu h2d=%llu d2h=%llu h_repair_h2d=%llu x_zero_words=%u h_zero_words=%u "
                "dispatch=%d invalid_h_rows=%u retire=%u stages=%llu,%llu,%llu,%llu\n",
                layer,pd,n,groups,U(r.launches),U(r.waits),valid?0:(status?status:-1),
                first,U(r.abi_elapsed_ns),U(r.h2d_bytes),U(r.d2h_bytes),U(r.h_repair_h2d_bytes),
                r.x_zero_words,r.h_zero_words,r.dispatch_status,r.invalid_h_rows,r.owner_must_retire,
                U(r.phase[0].submit_wait_ns),U(r.phase[1].submit_wait_ns),
                U(r.phase[2].submit_wait_ns),U(r.phase[3].submit_wait_ns));
            check(valid,"rows dispatch");
            expected_launches+=launches;
            expected_waits+=4;
            expected_h2d+=r.h2d_bytes;
            expected_d2h+=r.d2h_bytes;
            hot_h2d[pd]+=r.h2d_bytes;
            hot_d2h[pd]+=r.d2h_bytes;
            counts[pd]+=n;
        }
        std::copy(result.begin(),result.end(),y);
        return 0;
    }
