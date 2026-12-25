// SPDX-License-Identifier: Apache-2.0
// Test translation unit only: borrow the exact K2RT Native Arena and its guards.
// The shipped operator does not include any test, owner or file-handling code.
#include "dense_q4.cpp"
#define main unused_dense55_entry
#include "native55.cpp"
#undef main
#include "ffn56.hpp"
namespace f=k2rt::ffn56;

int main(int argc,char** argv) try {
    if(argc==2 && !std::strcmp(argv[1],"--abi")) {
        Session api;
        require(f::sizes(512,6144).temp==12582912,"shape ABI");
        std::cout<<"ffn56 ABI ok\n"; return 0;
    }
    require(argc==4 || argc==10,
            "--plan F M | check|timing PCI F M G.q4 U.q4 D.q4 X.f32 OUTPUT_PREFIX");
    const bool plan=argc==4, diag=!std::strcmp(argv[1],"check");
    require(plan?!std::strcmp(argv[1],"--plan"):(diag||!std::strcmp(argv[1],"timing")),"mode");
    const auto ff=number(argv[plan?2:3],5632,6144);
    const auto m=number(argv[plan?3:4],1,512);
    const auto b=f::sizes(m,ff);
    require(b.io && f::detail::policy(),"V7 contract");
    const uint64_t pci_id=plan?0:pci(argv[2]);
    const uint64_t output=b.io+3*guarded(b.temp);
    const k2rt_dense_shape_v1 shapes[]={{2048,ff,nullptr},{2048,ff,nullptr},{ff,2048,nullptr}};
    Session s;
    k2rt_dense_plan_v1 plans[3]{};
    uint64_t arena=guarded(b.io)+guarded(output);
    for(int i=0;i<3;++i){
        check(s.api.plan(&shapes[i],m,&plans[i]),"plan");
        arena+=guarded(plans[i].packed_weight_bytes);
    }
    if(plan){
        std::cout<<"{\"m\":"<<m<<",\"ff\":"<<ff<<",\"arena_bytes\":"<<arena
                 <<",\"io_bytes_each\":"<<b.io<<",\"temp_bytes_each\":"<<b.temp
                 <<",\"gate_bytes\":"<<plans[0].packed_weight_bytes<<",\"down_bytes\":"<<plans[2].packed_weight_bytes<<"}\n";
        return 0;
    }
    for(auto env:{"DENSE54_LIBRARY_REALPATH","DENSE54_XRE_REALPATH","DENSE54_XDNN_REALPATH","DENSE55_K2RT_REALPATH"})
        expect_dso(env);
    const auto emit=reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT,"k200_profile_emit"));
    const auto memory=reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT,"k200_profile_memory"));
    if(diag && (emit || memory)) {
        expect_dso("DENSE54_AUDIT_REALPATH");
        require(emit && memory,"incomplete observer");
    } else {
        require(!emit && !memory && !on("LD_PRELOAD"),"preload");
    }
    if(!diag)for(auto env:{"COMMON_Q4","GGML_KUNLUN_DIAGNOSTICS","KUNLUN_PP_STEP_PROFILE","KUNLUN_HPC55_TRACE"})
        require(!on(env),"profiling in timing");
    const std::string prefix=argv[9];
    require(!prefix.empty(),"prefix");
    using Bytes=std::vector<unsigned char>;
    Bytes raw[3];
    for(int i=0;i<3;++i) {
        raw[i]=read_exact<unsigned char>(argv[5+i],plans[i].raw_q4_bytes);
        for(size_t j=1;j<raw[i].size();j+=18) require((raw[i][j]&0x7c)!=0x7c,"nonfinite scale");
    }
    auto input=read_exact<float>(argv[8],b.io);
    for(float x:input)require(std::isfinite(x),"nonfinite x");
    const char* labels[]={"gate","up","h","y"};
    for(auto label:labels) if(diag||!std::strcmp(label,"y"))
        require(access((prefix+"."+label+".f32").c_str(),F_OK)!=0,"output exists");
    std::lock_guard<std::recursive_mutex> lock(kunlun::runtime_mutex());
    k2rt_dense_config_v1 cfg{0,K2RT_DENSE_Q4_GUARDS,pci_id,0,arena,b.io,output};
    phase("ffn56_open");
    const auto setup=ns([&]{check(s.api.open(&cfg,&s.ctx),"open");});
    auto ctx=s.ctx;
    k2rt_dense_weight* w[3]{};
    phase("ffn56_load");
    const auto load=ns([&]{for(int i=0;i<3;++i)
        check(s.api.load(ctx,&shapes[i],raw[i].data(),raw[i].size(),&w[i]),"load");});
    const f::Weights weights{f::borrow(*w[0]->native),f::borrow(*w[1]->native),f::borrow(*w[2]->native)};
    // Partition the parent's y allocation into four separately guarded views.
    f::Output out[4]{};
    size_t cursor=0;
    for(int i=0;i<4;++i) {
        size_t used=i==3?b.io:b.temp;
        out[i]={address(ctx->y,cursor+guard_bytes),used};
        cursor+=guarded(used);
    }
    require(cursor==ctx->y.bytes,"partition");
    f::Call call{0,int(m),1,{address(ctx->x),b.io},out[3],out[0],out[1],out[2]};
    phase("ffn56_input");
    const auto upload=ns([&]{
        check(guard_write(ctx,ctx->x,b.io),"x guards");
        check(transfer(ctx,address(ctx->x),input.data(),b.io,kunlun::host_to_device),"input");
    });
    std::array<std::vector<float>,4> gold;
    std::vector<uint32_t> scratch(cursor/4,guard_word);
    std::vector<float> xread(input.size());
    uint64_t read_ns=0,poison_ns=0;
    int runs=0;
    std::vector<std::pair<char,uint64_t>> events;
    events.reserve(10);
    k2rt_dense_stats_v1 stats{};
    {
        kunlun::Kernel kernel;
        const std::string order=diag?"AB":"ABABBABAAB";
        for(char arm:order) {
            check(live(ctx),"live");
            call.mode=arm=='A'?f::Mode::original:f::Mode::shared;
            phase("ffn56_poison");
            poison_ns+=ns([&]{
                std::fill(scratch.begin(),scratch.end(),guard_word);
                check(transfer(ctx,address(ctx->y,0),scratch.data(),cursor,kunlun::host_to_device),"poison");
            });
            const auto pre=ctx->workspace->activation_statistics();
            const auto prev=ctx->workspace->statistics().calls;
            phase(arm=='A'?"ffn56_A":"ffn56_B");
            f::Status status{};
            const auto elapsed=ns([&]{status=f::run(*ctx->workspace,kernel,weights,call);});
            require(status==f::Status::ok,"ffn run");
            phase("ffn56_read");
            const auto post=ctx->workspace->activation_statistics();
            require(ctx->workspace->statistics().calls==prev+3 && pre.rejected_calls==post.rejected_calls &&
                pre.prepare_calls+size_t(arm=='B')==post.prepare_calls &&
                pre.prepared_matmuls+2*size_t(arm=='B')==post.prepared_matmuls,"activation counts");
            read_ns+=ns([&]{
                check(transfer(ctx,scratch.data(),address(ctx->y,0),cursor,kunlun::device_to_host),"full outputs");
                check(guard_check(ctx,ctx->x,b.io),"x guards");
                check(transfer(ctx,xread.data(),address(ctx->x),b.io,kunlun::device_to_host),"x reread");
                for(auto v:w) check(guard_check(ctx,v->span,v->packed),"weight guards");
            });
            require(!std::memcmp(input.data(),xread.data(),b.io),"x changed");
            size_t pos=0;
            for(int j=0;j<4;++j) {
                const size_t bytes=out[j].bytes;
                const auto from=scratch.data()+pos;
                require(std::equal(guard.begin(),guard.end(),from) &&
                        std::equal(guard.begin(),guard.end(),from+guard.size()+bytes/4),"output guard");
                const auto data=from+guard.size();
                if(!runs){
                    gold[j].resize(bytes/4);
                    std::memcpy(gold[j].data(),data,bytes);
                    for(float v:gold[j])require(std::isfinite(v),"invalid reference");
                } else if(std::memcmp(gold[j].data(),data,bytes)) {
                    size_t first=0;
                    while(first<bytes/4 && !std::memcmp(&gold[j][first],data+first,4))++first;
                    std::cerr<<"mismatch "<<labels[j]<<" word "<<first<<" arm "<<arm<<'\n';
                    throw std::runtime_error("output mismatch");
                }
                pos+=guarded(bytes)/4;
            }
            events.emplace_back(arm,elapsed);
            ++runs;
        }
        check(s.api.stats(ctx,&stats),"stats");
        require(stats.weights==3 && stats.weight_uploads==3 && !stats.failed && stats.arena_peak<=arena,"owner stats");
        if(memory)memory();
    }
    phase("ffn56_close");
    const auto close_ns=ns([&]{s.close();});
    if(emit)emit();
    for(int j=0;j<4;++j)if(diag||j==3)save((prefix+"."+labels[j]+".f32").c_str(),gold[j]);
    std::cout<<"{\"m\":"<<m<<",\"ff\":"<<ff<<",\"runs\":"<<runs<<",\"check\":"<<(diag?"true":"false")
        <<",\"xdnn_glu\":"<<(f::detail::on("KUNLUN_XDNN_SWIGLU",true)?"true":"false")
        <<",\"same_words_per_comparison\":"<<(3*b.temp+b.io)/4<<",\"arena_peak\":"<<stats.arena_peak
        <<",\"workspace_hbm\":"<<stats.workspace_hbm<<",\"workspace_l3\":"<<stats.workspace_l3
        <<",\"setup_ns\":"<<setup<<",\"load_ns\":"<<load<<",\"input_ns\":"<<upload
        <<",\"read_ns\":"<<read_ns<<",\"poison_ns\":"<<poison_ns<<",\"close_ns\":"<<close_ns
        <<",\"events\":[";
    for(size_t i=0;i<events.size();++i)std::cout<<(i?",":"")<<"[\""<<events[i].first<<"\","<<events[i].second<<"]";
    std::cout<<"]}\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"ffn56 rejected: "<<e.what()<<'\n';
    return 1;
}
