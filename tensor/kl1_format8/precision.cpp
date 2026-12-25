// The build produces this include from the pinned earlier adaptive source,
// changing only its unused entry-point name. Fixture generation is identical.
#include "adaptive_no_main.inc"
#include <sys/stat.h>

namespace {

constexpr double strict_gate = 0.001;
constexpr unsigned full_limit = 32767;

Candidate prepare_full(const Dataset &f, const char *name, ScaleScope scope,
                       std::vector<uint8_t> &activations, std::vector<uint8_t> &weights) {
    const auto [m,n,whole]=f.s;
    const unsigned k=scope==ScaleScope::k_block_column ? whole/2 : whole;
    const auto step=[](float maximum) { return maximum?double(maximum)/full_limit:1.; };
    const auto encode=[](float value,double step_size) {
        const long q=std::lround(double(value)/step_size);
        require(std::abs(q)<=long(full_limit),"full-range signed code");
        return int16_t(q);
    };
    std::vector<double> as(m);
    for (unsigned row=0;row<m;++row) {
        float peak=0;
        for (unsigned i=0;i<whole;++i) peak=std::max(peak,std::abs(f.activation[size_t(row)*whole+i]));
        as[row]=step(peak);
    }
    Candidate out{name,true,{},{}};
    const int64_t domain=int64_t(k)*full_limit*full_limit;
    for (unsigned base=0;base<whole;base+=k) {
        std::vector<int16_t> a(size_t(m)*k),w(size_t(n)*k);
        std::vector<float> maxima(n);
        for (unsigned col=0;col<n;++col)
            for (unsigned i=0;i<k;++i) maxima[col]=std::max(maxima[col],std::abs(f.weight[size_t(col)*whole+base+i]));
        if (scope==ScaleScope::tensor) {
            const float common=*std::max_element(maxima.begin(),maxima.end());
            std::fill(maxima.begin(),maxima.end(),common);
        }
        std::vector<double> ws(n);
        for (unsigned col=0;col<n;++col) {
            ws[col]=step(maxima[col]);
            for (unsigned i=0;i<k;++i) w[size_t(col)*k+i]=encode(f.weight[size_t(col)*whole+base+i],ws[col]);
        }
        for (unsigned row=0;row<m;++row)
            for (unsigned i=0;i<k;++i) a[size_t(row)*k+i]=encode(f.activation[size_t(row)*whole+base+i],as[row]);
        std::vector<float> reference(size_t(m)*n);
        for (unsigned row=0;row<m;++row) {
            for (unsigned col=0;col<n;++col) {
                int64_t dot=0;
                for (unsigned i=k;i-- > 0;) dot+=int64_t(a[size_t(row)*k+i])*w[size_t(col)*k+i];
                require(std::abs(dot)<=domain,"full-range I64 reference exceeded its actual K bound");
                reference[size_t(row)*n+col]=float(dot);
            }
        }
        out.partitions.push_back({k,full_limit,append(activations,a),append(weights,w),as,std::move(ws),std::move(reference)});
    }
    return out;
}

struct Capacity { size_t activations, weights, host_scales, device_scales, output; };

Capacity capacity(const Candidate &candidate, Shape s) {
    Capacity out{0,0,0,3*scale_bytes,size_t(s.m)*s.n*sizeof(float)};
    const unsigned step=candidate.i16?sizeof(int16_t):sizeof(int8_t);
    for (const auto &part:candidate.partitions) {
        out.activations+=size_t(s.m)*part.k*step;
        out.weights+=size_t(s.n)*part.k*step;
        out.host_scales+=(part.a_scale.size()+part.w_scale.size())*sizeof(double);
    }
    return out;
}

void precision(const Dataset &f,const char *name,unsigned seed,unsigned pd,unsigned rounds) {
    const auto prepared=now();
    std::vector<uint8_t> a,w;
    std::array<Candidate,6> candidates{
        prepare<int8_t>(f,"a8-column",ScaleScope::column,a,w),
        prepare<int16_t>(f,"bounded-i16-column",ScaleScope::column,a,w),
        prepare<int16_t>(f,"bounded-i16-kblock",ScaleScope::k_block_column,a,w),
        prepare_full(f,"wide-i16-column",ScaleScope::column,a,w),
        prepare_full(f,"wide-i16-tensor",ScaleScope::tensor,a,w),
        prepare_full(f,"wide-i16-kblock",ScaleScope::k_block_column,a,w),
    };
    const auto preparation=now()-prepared;
    const size_t words=size_t(f.s.m)*f.s.n;
    Device d(a.size(),w.size(),4*words,4*words);
    auto &b=d.regions;
    b[0].set(a.data(),a.size()); b[1].set(w.data(),w.size()); b[2].set_sentinel();
    b[6].set_scale(127); b[7].set_scale(127); b[8].set_scale(32767); b[9].set_scale(0);
    std::array<float,scale_bytes/sizeof(float)> unit16;
    unit16.fill(32767);
    require(b[5].bytes()>=sizeof(unit16),"I16 Wmax storage");
    std::memcpy(b[5].initial.data()+guard,unit16.data(),sizeof(unit16));
    phase="resident precision experimental owner";
    const auto cold=now();
    d.open(pd);
    std::printf("{\"event\":\"precision_config\",\"pattern\":\"%s\",\"pd\":%u,\"m\":%u,\"n\":%u,\"k\":%u,\"seed\":%u,"
                "\"strict_source_gate\":%.9g,\"integer_gate\":%.9g,\"prepare_ns\":%llu,\"open_ns\":%llu}\n",name,pd,
                f.s.m,f.s.n,f.s.k,seed,strict_gate,integer_gate,(unsigned long long)preparation,(unsigned long long)(now()-cold));
    save("source-x.f32",f.activation); save("source-w.f32",f.weight); save("source-reference.f32",f.reference);
    size_t calls=0;
    for (unsigned round=0;round<rounds;++round) {
        const auto output_dir=std::string("round-")+std::to_string(round);
        require(mkdir(output_dir.c_str(),0700)==0,"create fresh precision output directory");
        for (size_t slot=0;slot<candidates.size();++slot) {
            const auto &arm=candidates[(round+seed)%2?candidates.size()-1-slot:slot];
            phase=arm.name;
            const auto footprint=capacity(arm,f.s);
            std::vector<double> actual(words),expected(words);
            double raw_error=0,raw_max=0;
            size_t raw_changed=0,part_index=0;
            uint64_t compute=0,restore=0;
            for (const auto &part:arm.partitions) {
                const auto t=arm.i16?launch<int16_t>(d,part,f,8,5):launch<int8_t>(d,part,f,6,7);
                compute+=t.wait;
                ++calls;
                const auto dots=read_y<float>(b[2]);
                const auto raw=compare(dots,part.raw_expected);
                raw_error=std::max(raw_error,raw.l2);
                raw_max=std::max(raw_max,raw.max_abs);
                raw_changed+=raw.changed;
                const auto prefix=output_dir+"/"+arm.name+"-part-"+std::to_string(part_index++);
                save((prefix+".f32").c_str(),dots);
                save((prefix+"-reference.f32").c_str(),part.raw_expected);
                const auto timer=now();
                for (unsigned row=0;row<f.s.m;++row) for (unsigned col=0;col<f.s.n;++col) {
                    const size_t i=size_t(row)*f.s.n+col;
                    const double scale=part.a_scale[row]*part.w_scale[col];
                    actual[i]+=double(dots[i])*scale;
                }
                restore+=now()-timer;
                for (unsigned row=0;row<f.s.m;++row) for (unsigned col=0;col<f.s.n;++col) {
                    const size_t i=size_t(row)*f.s.n+col;
                    expected[i]+=double(part.raw_expected[i])*(part.a_scale[row]*part.w_scale[col]);
                }
            }
            const std::vector<float> result(actual.begin(),actual.end()), reference(expected.begin(),expected.end());
            const double restored=compare(result,reference).l2;
            const auto source=compare(result,f.reference);
            const auto worst=worst_row(result,f.reference,f.s.n);
            require(std::isfinite(worst),"finite output row error");
            const bool integer_pass=raw_error<=integer_gate && restored<=integer_gate && raw_changed==0;
            const bool strict=integer_pass && source.l2<=strict_gate && worst<=strict_gate;
            save((std::string(arm.name)+".f32").c_str(),result);
            save((std::string(arm.name)+"-reference.f32").c_str(),reference);
            std::printf("{\"event\":\"precision_arm\",\"route\":\"%s\",\"round\":%u,\"slot\":%zu,\"parts\":%zu,\"k_tile\":%u,"
                "\"code_limit\":%u,\"integer_bound\":%llu,\"submit_wait_ns\":%llu,\"host_restore_ns\":%llu,\"weight_bytes\":%zu,"
                "\"activation_bytes\":%zu,\"host_scale_bytes\":%zu,\"device_scale_bytes\":%zu,\"output_bytes\":%zu,"
                "\"raw_integer_l2\":%.9g,\"raw_max_abs\":%.9g,\"raw_changed\":%zu,\"restored_integer_l2\":%.9g,"
                "\"source_l2\":%.9g,\"worst_row_l2\":%.9g,\"max_abs\":%.9g,\"integer_pass\":%s,\"strict\":%s}\n",
                arm.name,round,slot,arm.partitions.size(),arm.partitions[0].k,
                arm.partitions[0].code_limit,(unsigned long long)(uint64_t(arm.partitions[0].k)*arm.partitions[0].code_limit*arm.partitions[0].code_limit),
                (unsigned long long)compute,(unsigned long long)restore,footprint.weights,footprint.activations,footprint.host_scales,
                footprint.device_scales,footprint.output,raw_error,raw_max,raw_changed,restored,source.l2,worst,source.max_abs,
                integer_pass?"true":"false",strict?"true":"false");
        }
        for (unsigned i : {0u,1u,5u,6u,7u,8u}) b[i].check(0);
    }
    phase="retire full-code precision owner";
    sdk(d.close());
    std::printf("{\"event\":\"precision_pass\",\"calls\":%zu,\"words\":%zu}\n",calls,candidates.size()*words*rounds);
}

}  // namespace

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc==11,"expected DATASET PD M N K ROUNDS SEED WEIGHT XRE XDNN");
        const std::string pattern(argv[1]);
        const auto pd=number(argv[2],1),rounds=number(argv[6],4),seed=number(argv[7],65535);
        const Shape s{number(argv[3],32),number(argv[4],128),number(argv[5],2048)};
        require((pattern=="real" || pattern=="spike") && s.m==32 && s.n==128 && s.k==2048 && rounds>=2,
                "explicit dense-qualified precision geometry");
        phase="loaded experimental SDK";
        check_library(dlsym(RTLD_DEFAULT,"xpu_wait"),argv[9]);
        check_library(reinterpret_cast<const void *>(&xdnn::create_context),argv[10]);
        precision(Dataset(s,seed,pattern,argv[8]),argv[1],seed,pd,rounds);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"precision16 phase=%s error=%s\n",phase,e.what());
        return 1;
    }
}
