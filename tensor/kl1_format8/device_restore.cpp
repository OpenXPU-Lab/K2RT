#include "precision_cap_no_main.inc"
#include "device_restore.h"

namespace {

using kl1_i16::Restore;
constexpr unsigned batch_size=8;
constexpr double global_gate=0.000015;

struct Global {
    double a_step,w_step;
    std::vector<int16_t> a,w;
    std::vector<float> expected;

    explicit Global(const Dataset &f) : a_step(step(f.activation)),w_step(step(f.weight)),
        a(codes(f.activation,a_step)),w(codes(f.weight,w_step)),expected(f.reference.size()) {
        for (unsigned r=0;r<f.s.m;++r) for (unsigned c=0;c<f.s.n;++c) {
            int64_t dot=0;
            for (unsigned i=f.s.k;i-- > 0;) dot+=int64_t(a[size_t(r)*f.s.k+i])*w[size_t(c)*f.s.k+i];
            require(uint64_t(std::abs(dot))<=uint64_t(f.s.k)*full_limit*full_limit,"global dot bound");
            expected[size_t(r)*f.s.n+c]=float(double(dot)*(a_step*w_step));
        }
    }

    static double step(const std::vector<float> &data) {
        float peak=0;
        for (const auto x:data) peak=std::max(peak,std::abs(x));
        return peak?double(peak)/full_limit:1.;
    }

    static std::vector<int16_t> codes(const std::vector<float> &data,double step) {
        std::vector<int16_t> out;
        out.reserve(data.size());
        for (const auto x:data) {
            const long q=std::lround(double(x)/step);
            require(std::abs(q)<=long(full_limit),"global signed code");
            out.push_back(int16_t(q));
        }
        return out;
    }
};

size_t negate_and_append(std::vector<uint8_t> &all,size_t offset,size_t elements) {
    std::vector<int16_t> neg(elements);
    std::memcpy(neg.data(),all.data()+offset,elements*sizeof(int16_t));
    for (auto &word:neg) word=-word;
    return append(all,neg);
}

std::vector<float> download(const Buffer &source,size_t size) {
    std::vector<float> out(size);
    sdk(xpu_memcpy(out.data(),source.view<float>(),size*sizeof(float),XPU_DEVICE_TO_HOST));
    return out;
}

std::vector<float> repeat(const std::vector<float> &one,unsigned size,bool raw) {
    std::vector<float> all;
    all.reserve(one.size()*size);
    for (unsigned slot=0;slot<size;++slot)
        for (float x:one) all.push_back(slot%2 && (!raw || x!=0) ? -x : x);
    return all;
}

struct Route { const char *name; Restore kind; unsigned calls; };
constexpr std::array<Route,4> routes{{
    {"host-column",Restore::raw,1},
    {"device-separable",Restore::separable,3},
    {"device-dense",Restore::dense,2},
    {"global-max",Restore::global_max,1},
}};

void experiment(const Dataset &f,const char *pattern,unsigned seed,unsigned pd,unsigned rounds) {
    const auto prep=now();
    const auto [m,n,k]=f.s;
    const auto words=size_t(m)*n;
    std::vector<uint8_t> a,w,scales;
    const auto prepared=prepare_full(f,"device-column",ScaleScope::column,a,w);
    const auto &column=prepared.partitions.front();
    const Global global(f);
    const size_t a_col_neg=negate_and_append(a,column.x,global.a.size());
    const size_t a_gl=append(a,global.a), a_gl_neg=negate_and_append(a,a_gl,global.a.size()), w_gl=append(w,global.w);
    const std::vector<float> rows(column.a_scale.begin(),column.a_scale.end());
    const std::vector<float> cols(column.w_scale.begin(),column.w_scale.end());
    std::vector<float> wrong=cols;
    std::rotate(wrong.begin(),wrong.begin()+1,wrong.end());
    std::vector<float> dense(words),host_gold(words);
    for (size_t i=0;i<words;++i) {
        const double step=column.a_scale[i/n]*column.w_scale[i%n];
        dense[i]=float(step);
        host_gold[i]=float(double(column.raw_expected[i])*step);
    }
    const size_t row_at=append(scales,rows), col_at=append(scales,cols), wrong_at=append(scales,wrong),
                 dense_at=append(scales,dense);
    const std::vector<float> global_wmax(scale_bytes/sizeof(float),float(global.w_step*32767.));
    const size_t global_wmax_at=append(scales,global_wmax);
    const auto prep_ns=now()-prep;
    const size_t batch_bytes=words*batch_size*sizeof(float);
    Device device(a.size(),w.size(),batch_bytes,batch_bytes);
    auto &b=device.regions;
    b[0].set(a.data(),a.size()); b[1].set(w.data(),w.size());
    for (unsigned i:{2u,3u,4u,9u}) b[i].set_sentinel();
    require(scales.size()<=b[5].bytes(),"scale scratch layout capacity");
    scales.resize(b[5].bytes());
    b[5].set(scales.data(),scales.size());
    b[6].set_scale(32767); b[7].set_scale(32767); b[8].set_scale(float(global.a_step*32767.));
    phase="open I16 device-restore";
    const auto cold=now();
    device.open(pd);
    const auto open_ns=now()-cold;
    const kl1_i16::ResidentRestore fc(*device.context,m,n,k);
    const auto at=[&](size_t byte) { return reinterpret_cast<const float *>(b[5].view<uint8_t>()+byte); };
    save("source-x.f32",f.activation); save("source-w.f32",f.weight); save("source-reference.f32",f.reference);
    save("host-reference.f32",host_gold); save("raw-reference.f32",column.raw_expected); save("global-reference.f32",global.expected);
    std::printf("{\"event\":\"restore_config\",\"pattern\":\"%s\",\"seed\":%u,\"pd\":%u,\"m\":%u,\"n\":%u,\"k\":%u,"
                "\"code\":%u,\"source_gate\":%.9g,\"restore_gate\":%.9g,\"prepare_ns\":%llu,\"open_ns\":%llu}\n",
                pattern,seed,pd,m,n,k,full_limit,strict_gate,global_gate,(unsigned long long)prep_ns,(unsigned long long)open_ns);
    size_t calls=0,outputs=0;
    auto run=[&](const Route &route,unsigned batch,unsigned round,bool control) {
        phase=route.name;
        const bool global_mode=route.kind==Restore::global_max;
        const bool host=route.kind==Restore::raw;
        for (unsigned i:{2u,3u,4u,9u}) b[i].reset();
        std::vector<float> native(batch*words);
        const auto start=now();
        for (unsigned slot=0;slot<batch;++slot) {
            const bool neg=slot%2;
            const size_t ax=global_mode?(neg?a_gl_neg:a_gl):(neg?a_col_neg:column.x);
            const size_t wx=global_mode?w_gl:column.w;
            const size_t out=slot*words;
            const kl1_i16::Input in{reinterpret_cast<const int16_t *>(b[0].view<uint8_t>()+ax),
                reinterpret_cast<const int16_t *>(b[1].view<uint8_t>()+wx),b[global_mode?8:6].view<float>(),
                global_mode?at(global_wmax_at):b[7].view<float>(),at(row_at),at(control?wrong_at:col_at),at(dense_at)};
            const kl1_i16::Output dst{b[2].view<float>()+out,b[3].view<float>()+out,b[4].view<float>()+out,b[9].view<float>()};
            sdk(fc.enqueue(in,dst,route.kind));
        }
        const auto submitted=now();
        sdk(xpu_wait(device.stream));
        const auto completed=now();
        sdk(xpu_memcpy(native.data(),b[host?2:4].view<float>(),native.size()*sizeof(float),XPU_DEVICE_TO_HOST));
        const auto downloaded=now();
        auto result=host?std::vector<float>(native.size()):std::move(native);
        uint64_t cpu=0;
        if (host) {
            const auto started=now();
            for (size_t i=0;i<result.size();++i)
                result[i]=float(double(native[i])*(column.a_scale[(i%words)/n]*column.w_scale[i%n]));
            cpu=now()-started;
        }
        const auto reference=repeat(global_mode?global.expected:host_gold,batch,false);
        const auto source=repeat(f.reference,batch,false);
        const auto ref=compare(result,reference);
        const auto src=compare(result,source);
        const double worst=worst_row(result,source,n), worst_restore=worst_row(result,reference,n);
        size_t changed=0;
        if (!global_mode) {
            const auto raw=host?native:download(b[2],batch*words);
            changed=compare(raw,repeat(column.raw_expected,batch,true)).changed;
            require(changed==0,"I16 raw output differs from signed I64 reference");
        }
        const size_t written=batch*words*sizeof(float);
        b[2].check(global_mode?0:written);
        b[3].check(route.kind==Restore::separable?written:0);
        b[4].check(host?0:written);
        b[9].check(4*sizeof(float));
        const auto prefix=std::string(route.name)+"-b"+std::to_string(batch)+"-r"+std::to_string(round);
        save((prefix+".f32").c_str(),result);
        if (host) save((prefix+"-raw.f32").c_str(),native);
        require(std::isfinite(worst)&&std::isfinite(worst_restore)&&(!control || ref.l2>0.01),"scale-order negative control failed");
        std::printf("{\"event\":\"restore_arm\",\"route\":\"%s\",\"batch\":%u,\"round\":%u,\"calls\":%u,\"waits\":1,"
                "\"submit_ns\":%llu,\"submit_wait_ns\":%llu,\"d2h_ns\":%llu,\"cpu_restore_ns\":%llu,"
                "\"raw_changed\":%zu,\"restore_l2\":%.9g,\"restore_row_l2\":%.9g,\"source_l2\":%.9g,\"worst_row_l2\":%.9g,\"strict\":%s}\n",
                route.name,batch,round,batch*route.calls,(unsigned long long)(submitted-start),
                (unsigned long long)(completed-start),(unsigned long long)(downloaded-completed),(unsigned long long)cpu,
                changed,ref.l2,worst_restore,src.l2,worst,
                (!control && std::max(ref.l2,worst_restore)<=global_gate && std::max(src.l2,worst)<=strict_gate)?"true":"false");
        calls+=batch*route.calls;
        outputs+=batch*words;
    };
    for (unsigned batch:{1u,batch_size}) for (unsigned round=0;round<rounds;++round)
        for (size_t i=0;i<routes.size();++i)
            run(routes[(round+seed)%2?routes.size()-1-i:i],batch,round,false);
    run({"wrong-columns",Restore::separable,3},1,0,true);
    for (unsigned i:{0u,1u,5u,6u,7u,8u}) b[i].check(0);
    phase="retire I16 device-restore";
    sdk(device.close());
    std::printf("{\"event\":\"restore_pass\",\"calls\":%zu,\"words\":%zu}\n",calls,outputs);
}

}  // namespace

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc==9,"expected DATASET PD ROUNDS SEED WEIGHT XRE XDNN SOURCE_CONTRACT");
        const std::string pattern(argv[1]);
        const auto pd=number(argv[2],1),rounds=number(argv[3],5),seed=number(argv[4],65535);
        require((pattern=="real" || pattern=="spike") && rounds>=2 && std::string(argv[8])=="cap30000-source0.1pct",
                "explicit 30000 device restore contract");
        phase="exact SDK identity";
        check_library(dlsym(RTLD_DEFAULT,"xpu_wait"),argv[6]);
        check_library(reinterpret_cast<const void *>(&xdnn::create_context),argv[7]);
        experiment(Dataset({32,128,2048},seed,pattern,argv[5]),argv[1],seed,pd,rounds);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"device_restore phase=%s error=%s\n",phase,e.what());
        return 1;
    }
}
