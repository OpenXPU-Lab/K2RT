#include <xpu/xdnn.h>
#define main l39_copy_prior_entry
#include "copy.cpp"
#undef main

namespace {

namespace xdnn=baidu::xpu::api;

struct CopyContext {
    XPUStream stream=nullptr;
    xdnn::Context *ctx=nullptr;

    void open() {
        checked(xpu_stream_create(&stream));
        ctx=xdnn::create_context();
        require(ctx && stream && ctx->dev().type()==xdnn::kXPU1 && ctx->max_ptr_size()==4,"KL1 context");
        ctx->set_stream(stream,false);
        checked(ctx->set_ncluster(1));
        checked(ctx->set_nsdnn(4));
        require(ctx->get_stream()==stream && ctx->ncluster()==1 && ctx->nsdnn()==4,"fixed original copy placement");
    }

    void close() {
        if (!stream) return;
        checked(xpu_wait(stream));
        if (ctx) {
            ctx->set_stream(nullptr,false);
            xdnn::destroy_context(ctx);
            ctx=nullptr;
        }
        checked(xpu_stream_destroy(stream));
        stream=nullptr;
    }

    ~CopyContext() {
        try { close(); }
        catch (const std::exception &err) { std::fprintf(stderr,"copy context cleanup: %s\n",err.what()); }
    }
};

void native(const Attributes &attrs,size_t bytes,unsigned rounds,unsigned seed,uint64_t bound) {
    const size_t slot=bytes+2*pad,total=2*slot;
    require(!attrs.l3_rc && attrs.l3==bound && total<=std::min(ceiling,bound/16),"same-source bounded l3 budget");
    phase="bounded device allocation";
    Region g(total,XPU_MEM_MAIN), l(total,XPU_MEM_L3);
    const auto gp=reinterpret_cast<uintptr_t>(g.base),lp=reinterpret_cast<uintptr_t>(l.base);
    require(gp+total<=lp || lp+total<=gp,"distinct HBM and L3 ownership");
    Slice g0(g,0,bytes,0x54),g1(g,slot,bytes,0x6e),l0(l,0,bytes,0x93),l1(l,slot,bytes,0xe2);
    std::vector<uint8_t> input(bytes),wrong(bytes),blank(bytes,0x36);
    for (size_t i=0;i<bytes;++i) {
        input[i]=uint8_t(mix(seed+uint32_t(i)+0xc7f4113eu));
        wrong[i]=input[i]^0x80;
    }
    g0.init(input); l0.init(input); g1.init(blank); l1.init(blank);
    g0.verify(input); l0.verify(input);
    save("reference",input); save("negative-reference",wrong);
    CopyContext owner;
    owner.open();
    std::printf("{\"event\":\"native_config\",\"pd\":%u,\"seed\":%u,\"payload\":%zu,\"rounds\":%u,\"l3_bytes\":%zu}\n",
                attrs.pd,seed,bytes,rounds,total);
    struct Route { const char *name; Slice &src,&out; Slice *via=nullptr; };
    const std::array<Route,5> routes{{{"hbm-hbm",g0,g1},{"hbm-l3",g0,l1},{"l3-hbm",l0,g1},
                                      {"l3-l3",l0,l1},{"hbm-l3-hbm",g0,g1,&l1}}};
    size_t transformations=0;
    auto run=[&](const Route &r,unsigned round,const std::vector<uint8_t> &expected) {
        phase=r.name;
        r.out.init(blank);
        if (r.via) r.via->init(blank);
        const auto start=now();
        checked(xdnn::copy<uint8_t>(owner.ctx,r.src.body(),r.via?r.via->body():r.out.body(),bytes));
        const auto submit_first=now();
        if (r.via) checked(xdnn::copy<uint8_t>(owner.ctx,r.via->body(),r.out.body(),bytes));
        const auto submit_second=now();
        checked(xpu_wait(owner.stream));
        const auto complete=now();
        save(r.name,r.out.verify(expected));
        r.src.verify(expected);
        if (r.via) r.via->verify(expected);
        transformations+=r.via?2:1;
        std::printf("{\"event\":\"native_sample\",\"route\":\"%s\",\"round\":%u,\"bytes\":%zu,\"calls\":%u,"
                    "\"first_submit_ns\":%llu,\"total_submit_ns\":%llu,\"submit_wait_ns\":%llu,\"waits\":1}\n",
                    r.name,round,bytes,r.via?2:1,(unsigned long long)(submit_first-start),
                    (unsigned long long)(submit_second-start),(unsigned long long)(complete-start));
    };
    for (unsigned round=0;round<rounds;++round)
        for (size_t i=0;i<routes.size();++i)
            run(routes[(round+seed)%2?routes.size()-1-i:i],round,input);
    l0.init(wrong);
    run({"negative-route",l0,g1},0,wrong);
    owner.close();
    l.close(); g.close();
    std::printf("{\"event\":\"native_pass\",\"calls\":%zu,\"verified_bytes\":%zu}\n",transformations,transformations*bytes);
}

}  // namespace

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc==8,"expected PD KIB ROUNDS SEED AUDITED_BYTES XRE XDNN");
        const unsigned pd=number(argv[1],1),kb=number(argv[2],256),rounds=number(argv[3],16),seed=number(argv[4],65535);
        const auto bound=number(argv[5],UINT64_MAX);
        require((kb==4 || kb==64 || kb==256) && rounds>=2 && bound,"held-in native copy sizes");
        linked_xre(argv[6]);
        Dl_info info{};
        require(dladdr(reinterpret_cast<const void *>(&xdnn::create_context),&info) && info.dli_fname &&
                std::filesystem::canonical(argv[7])==std::filesystem::canonical(info.dli_fname),"locked XDNN identity");
        native(Attributes(pd),kb*1024u,rounds,seed,bound);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"l39 native copy phase=%s error=%s\n",phase,e.what());
        return 1;
    }
}
