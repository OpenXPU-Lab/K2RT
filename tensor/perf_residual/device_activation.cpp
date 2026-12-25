#define main residual_reference_entry
#include "residual.cpp"
#undef main
#include "activation_reference.h"

namespace {
namespace api = baidu::xpu::api;

struct Program {
    Region code;
    XPUFunc handle = nullptr;
    Program(const char *file, size_t size, const char *name, unsigned args)
        : code((size + 63) & ~size_t(63)) {
        require(size && size <= 8192 && size % 4 == 0, "image size");
        const auto bytes = read_raw<uint8_t>(file, size);
        const size_t extent = code.initial.size() - 2*guard;
        std::fill_n(code.initial.data()+guard,extent,0);
        std::memcpy(code.initial.data()+guard,bytes.data(),size);
        code.allocate();
        code.upload();
        sdk(xpu_wait(nullptr));
        verify();
        sdk(xpu_create_cl_func(&handle,reinterpret_cast<uintptr_t>(code.data<uint8_t>()),
                               extent,0,args,0,name,true));
        require(handle, "admitted activation image");
    }
    void verify() const {
        std::vector<uint8_t> bytes;
        code.download(bytes);
        sdk(xpu_wait(nullptr));
        code.check(bytes,true);
    }
    void submit(XPUStream stream, std::initializer_list<const Region *> views,
                std::initializer_list<uint32_t> scalars) const {
        sdk(xpu_launch_config(4,16,stream));
        unsigned offset = 0;
        for (const auto *view : views) {
            const uint64_t ptr = reinterpret_cast<uintptr_t>(view->data<uint8_t>());
            sdk(xpu_launch_argument_set(&ptr,8,offset));
            offset += 8;
        }
        for (const auto value : scalars) {
            sdk(xpu_launch_argument_set(&value,4,offset));
            offset += 4;
        }
        sdk(xpu_launch_async(handle));
    }
};

void run_activation(unsigned pd, Shape s, unsigned rounds, const char *wfile, const char *xfile, char **images) {
    stage_name = "activation reference";
    const Work work(s,wfile,xfile);
    const uint32_t logical = s.t*s.k, padded = physical_m*s.k, outputs = s.t*s.n;
    const auto oracle = activation_fp32(work.input.x,padded);
    for (float max : oracle.maxima) require(max >= std::ldexp(1.0f,-119), "admitted scale range");
    const auto encoded_golden = integer_oracles(s,Codes{oracle.codes,oracle.maxima},work.w);
    stage_name = "activation identity";
    int available = 0,current = -1;
    uint64_t pci = 0,model = 0;
    sdk(xpu_device_count(&available));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,pd));
    sdk(xpu_device_get_attr(&model,XPUATTR_MODEL,pd));
    require(available == 2 && current == int(pd) && pci == 0x100 && model == 0,"K200 identity");
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    require(stream,"explicit stream");
    auto *ctx = api::create_context();
    require(ctx,"XDNN context");
    ctx->set_stream(stream,false);
    sdk(ctx->set_ncluster(1));
    sdk(ctx->set_nsdnn(4));
    require(ctx->get_stream()==stream && ctx->dev().type()==api::kXPU1 && ctx->max_ptr_size()==4 &&
            ctx->ncluster()==1 && ctx->nsdnn()==4,"XDNN placement");
    const Program scan(images[0],std::stoul(images[1]),"k2rt_perf_xq_max",5),
        high(images[2],std::stoul(images[3]),"k2rt_perf_xq_high",14),
        low(images[4],std::stoul(images[5]),"k2rt_perf_xq_low",10),
        sum(images[6],std::stoul(images[7]),"k2rt_perf_residual_sum",12);
    stage_name = "activation allocations";
    const auto bytes = outputs*sizeof(float), physical_bytes = size_t(physical_m)*s.n*sizeof(float);
    Region x(work.input.x.data(),logical*sizeof(float)), residue(logical*sizeof(float)), last(bytes);
    std::array<Region,2> q{Region(size_t(padded)),Region(size_t(padded))},
        max{Region(size_t(64)),Region(size_t(64))}, stats{Region(size_t(4096)),Region(size_t(4096))},
        w{Region(work.w.q[0].data(),work.w.q[0].size()),Region(work.w.q[1].data(),work.w.q[1].size())},
        wm{Region(work.w.max[0]),Region(work.w.max[1])};
    std::array<Region,4> y{Region(physical_bytes),Region(physical_bytes),Region(physical_bytes),Region(physical_bytes)},
        ym{Region(0.0f),Region(0.0f),Region(0.0f),Region(0.0f)};
    std::vector<Region *> regions{&x,&residue,&last};
    for (auto *set : {&q,&max,&stats,&w,&wm}) for (auto &r : *set) regions.push_back(&r);
    for (auto *set : {&y,&ym}) for (auto &r : *set) regions.push_back(&r);
    for (auto *r : regions) r->allocate();
    std::vector<const Region *> all(regions.begin(),regions.end());
    for (const auto *program : {&scan,&high,&low,&sum}) all.push_back(&program->code);
    for (size_t i=0;i<all.size();++i) for (size_t j=i+1;j<all.size();++j) {
        const auto a=uintptr_t(all[i]->base),b=uintptr_t(all[j]->base);
        require(a+all[i]->initial.size()<=b || b+all[j]->initial.size()<=a,"overlapping allocation");
    }
    for (auto *r : regions) r->upload();
    sdk(xpu_wait(nullptr));
    std::vector<uint8_t> raw;
    auto verify = [&](const Region &r,bool immutable=false) {
        r.download(raw);
        sdk(xpu_wait(nullptr));
        r.check(raw,immutable);
    };
    for (auto *r : regions) verify(*r,true);
    auto encode_graph = [&] {
        scan.submit(stream,{&x,&stats[0]},{logical});
        high.submit(stream,{&x,&stats[0],&q[0],&residue,&stats[1],&max[0]},{logical,padded});
        low.submit(stream,{&residue,&stats[1],&q[1],&max[1]},{logical,padded});
    };
    auto check_codes = [&] {
        size_t bad = 0;
        for (unsigned level=0;level<2;++level) {
            verify(q[level]);
            for (size_t i=0;i<padded;++i) bad += raw[guard+i] != uint8_t(oracle.codes[level][i]);
            verify(max[level]);
            for (unsigned lane=0;lane<16;++lane)
                bad += std::memcmp(raw.data()+guard+4*lane,&oracle.maxima[level],4) != 0;
            verify(stats[level]);
        }
        verify(residue);
        for (size_t i=0;i<logical;++i) bad += std::memcmp(raw.data()+guard+4*i,&oracle.residual[i],4) != 0;
        return bad;
    };
    std::vector<float> output(outputs);
    unsigned issued = 0;
    for (unsigned round=0;round<rounds;++round) {
        stage_name = "activation isolated qualification";
        const auto start = now();
        encode_graph();
        const auto submit = now();
        sdk(xpu_wait(stream));
        const auto end = now();
        issued += 3;
        const auto mismatch = check_codes();
        std::printf("{\"event\":\"activation_fp32\",\"round\":%u,\"logical_t\":%u,\"start_ns\":%llu,"
                    "\"submitted_ns\":%llu,\"end_ns\":%llu,\"mismatched_words\":%zu,"
                    "\"xmax\":%.9g,\"residual_max\":%.9g}\n",round,s.t,(unsigned long long)start,
                    (unsigned long long)submit,(unsigned long long)end,mismatch,oracle.maxima[0],oracle.maxima[1]);
        require(mismatch==0,"new FP32 activation code/residual/scale differed");
        stage_name = "activation full resident path";
        const auto chain_start = now();
        encode_graph();
        for (unsigned j=0;j<4;++j) {
            const auto a=terms[j][0],b=terms[j][1];
            sdk(k2rt_xdnn_fc_i8(ctx,physical_m,s.n,s.k,q[a].data<int8_t>(),w[b].data<int8_t>(),
                               y[j].data<float>(),max[a].data<float>(),wm[b].data<float>(),ym[j].data<float>()));
        }
        sum.submit(stream,{&y[0],&y[1],&y[2],&y[3],&last},{outputs,4});
        const auto chain_submit = now();
        sdk(xpu_wait(stream));
        const auto chain_end = now();
        issued += 8;
        sdk(xpu_memcpy(output.data(),last.data<float>(),bytes,XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
        const auto chain_read = now();
        verify(last);
        Error ordered;
        size_t outside = 0;
        for (size_t i=0;i<outputs;++i) {
            float value=encoded_golden[0][i];
            double absolute=std::abs(value);
            for (unsigned term=1;term<4;++term) {
                value+=encoded_golden[term][i];
                absolute+=std::abs(encoded_golden[term][i]);
            }
            ordered.add(output[i],value);
            outside+=std::abs(double(output[i])-value)>1e-4+absolute*5e-6;
        }
        const auto q8 = compare(output,work.input.y);
        std::printf("{\"event\":\"activation_chain\",\"round\":%u,\"logical_t\":%u,\"start_ns\":%llu,"
                    "\"submitted_ns\":%llu,\"end_ns\":%llu,\"readback_ns\":%llu,"
                    "\"outside_bound\":%zu,\"l2_vs_int32_ordered\":%.10g,\"l2_vs_q8_f32\":%.10g,"
                    "\"max_abs_vs_q8_f32\":%.10g}\n",round,s.t,(unsigned long long)chain_start,
                    (unsigned long long)chain_submit,(unsigned long long)chain_end,(unsigned long long)chain_read,
                    outside,ordered.l2(),q8.l2(),q8.max_abs);
        require(outside==0 && ordered.l2()<=5e-6 && check_codes()==0,"FP32 activation chain numeric gate");
    }
    stage_name = "activation retirement";
    verify(x,true);
    for (const auto *set : {&w,&wm}) for (const auto &r:*set) verify(r,true);
    for (const auto &r:y) {
        verify(r);
        for (size_t i=outputs;i<physical_m*s.n;++i) {
            float padded_output;
            std::memcpy(&padded_output,raw.data()+guard+i*4,4);
            require(padded_output==0.0f,"FC padded output");
        }
    }
    for (const auto &r:ym) verify(r);
    for (const auto *program : {&scan,&high,&low,&sum}) program->verify();
    for (auto it=regions.rbegin();it!=regions.rend();++it) (*it)->close();
    api::destroy_context(ctx);
    sdk(xpu_stream_destroy(stream));
    std::printf("{\"event\":\"activation_pass\",\"launches\":%u}\n",issued);
}
}

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc==16,"expected PD T ROUNDS XRE XDNN W X and four pairs of images and lengths");
        const unsigned pd=std::stoul(argv[1]),t=std::stoul(argv[2]),rounds=std::stoul(argv[3]);
        require(pd<=1 && (t==1||t==28) && (rounds==1||rounds==5),"fixed activation fixture shape");
        const void *symbols[]{dlsym(RTLD_DEFAULT,"xpu_wait"),reinterpret_cast<const void *>(&api::create_context)};
        for (unsigned i=0;i<2;++i) {
            Dl_info info{};
            require(symbols[i] && dladdr(symbols[i],&info) && info.dli_fname &&
                    std::filesystem::canonical(info.dli_fname)==std::filesystem::canonical(argv[4+i]),"loaded SDK identity");
        }
        run_activation(pd,Shape{2048,2048,t},rounds,argv[6],argv[7],argv+8);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"residual activation stage=%s error=%s\n",stage_name,e.what());
        return 1;
    }
}
