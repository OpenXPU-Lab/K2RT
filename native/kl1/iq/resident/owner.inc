// Two disjoint N shards. Borrow the existing owner, never open a second runtime.
    q644::Weights heads[2]{};
    void head_load(std::ifstream &model){
        using namespace q644;
        const auto then=ns();
        auto src=read(model,11006752,417177600,"3aca187e11ae144e062f7de1a8873b18e18b39c28a31427256e4f8aeafaccdb1");
        const char* wsha[]={"fff78699a9551f1a71ef4e18947564c038c2c359481381e5109fb1d5087436de","c50f855f59885b6a3e383cfbcaa1cccd422cf48994eb02f93e64952b7065fde4"};
        const char* ssha[]={"dd3dca265c2722527e037e92763eba61cddb4bfa1e505b5eb337488354f7738d","f77074b6a4e73780926c2c146d907dc4562237ddff3d574ec589f5635c27daca"};
        for(unsigned pd=0;pd<2;pd++){
            auto &v=heads[pd];v.s=s;v.pd=pd;v.capacity=N/2;
            uint64_t pos=0;
            auto add=[&](uint64_t bytes){
                auto z=view(pd,19+pd,pos,bytes);pos+=bytes;
                check(!(z.offset%256),"head alignment");
                return A{z.id,z.offset,z.bytes,K2RT_V04_PTR,0};
            };
            v.w=add(K*N/2);v.sc=add(512*N/2);v.x=add(K*4);v.q=add(131072);v.a=add(512);v.y=add(N*2);
            namespace kl=k2rt::kl1;
            constexpr kl::WeightKey key{kl::WeightLayout::q6_k_w8_k16,K,N/2};
            kl::Bytes raw{};
            kl::NativeWeight layout{};
            check(kl::describe(key,layout)==kl::WeightStatus::ok &&
                  layout.planes[1].offset==v.w.bytes &&
                  kl::raw_shard(key,N,pd*(N/2),{src.data(),src.size()},raw)==kl::WeightStatus::ok,
                  "head layout");
            Buf packed;
            check(kl::pack_owned(key,raw,{},packed)==kl::WeightStatus::ok,"head pack");
            check(packed.size()==v.w.bytes+v.sc.bytes && digest(packed.data(),v.w.bytes)==wsha[pd] &&
                  digest(packed.data()+v.w.bytes,v.sc.bytes)==ssha[pd],"head shard pin");
            upload(pd,{v.w.value,v.w.offset,v.w.bytes},packed.data(),v.w.bytes);
            upload(pd,{v.sc.value,v.sc.offset,v.sc.bytes},packed.data()+v.w.bytes,v.sc.bytes);
            std::fprintf(stderr,"K44 head_prepare pd=%u W=%s S=%s bytes=%zu\n",pd,wsha[pd],ssha[pd],packed.size());
        }
        std::fprintf(stderr,"K44 head_init_ns=%llu\n",U(ns()-then));
    }
    void head_bind(){
        for(auto &v:heads){
            v.quant=bind_image(v.pd,{"quant.loader.bin","_Z8q6_quantPaPfPKvii","594363b20fbe5917169e287248261e47401f0e5ad2ee038384a7a2fbace99f98",3136,16,5,{1,1,1,2,2}},false);
            v.mat=bind_image(v.pd,{"onchip.loader.bin","_Z9q6_onchipPfPKaS1_iiPKfS3_","be4dbc097f3b8d0586033354fb3bff0af83aa4d0fc865fa95a27a31e2328f7cf",11200,8,7,{1,1,1,2,2,1,1}},true);
            v.select(q644::N/2);
        }
    }
    int head(const float *x,float *y){
        check(ready && x && y,"head session");
        auto start=ns();
        k2rt_v04_report r{},t{};
        rc(k2rt_v04_report_state(s,&r),"before head");
        check(idle(r,3),"head busy");
        q644::run(heads,2,x,y);
        rc(k2rt_v04_report_state(s,&t),"after head");
        check(idle(t,3) && t.launches==r.launches+4 && t.launch_attempts==r.launch_attempts+4 &&
              t.waits==r.waits+2 && t.h2d_bytes==r.h2d_bytes+16384 && t.d2h_bytes==r.d2h_bytes+993280,"head accounting");
        for(unsigned p=0;p<2;p++){hot_h2d[p]+=8192;hot_d2h[p]+=496640;}
        expected_launches+=4;expected_waits+=2;expected_h2d+=16384;expected_d2h+=993280;
        std::fprintf(stderr,"K44 head ns=%llu launch_ns=%llu wait_ns=%llu upload_ns=%llu download_ns=%llu\n",U(ns()-start),
                     U(t.launch_ns-r.launch_ns),U(t.wait_ns-r.wait_ns),U(t.upload_ns-r.upload_ns),U(t.download_ns-r.download_ns));
        return 0;
    }
