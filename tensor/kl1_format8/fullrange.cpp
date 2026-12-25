#define main format8_smoke_main
#include "check.cpp"
#undef main

namespace {

constexpr int16_t peak = 32767;

struct Dense {
    Shape shape;
    std::vector<int16_t> a, w;
    std::vector<int64_t> dots;
    uint64_t bound;

    Dense(Shape s, unsigned seed) : shape(s), a(size_t(s.m)*s.k), w(size_t(s.n)*s.k),
                                    dots(size_t(s.m)*s.n), bound(uint64_t(s.k)*peak*peak) {
        for (size_t i=0;i<a.size();++i) a[i]=int16_t(int(mix(seed+uint32_t(i)+0x34158a71u)%65535u)-peak);
        for (size_t i=0;i<w.size();++i) w[i]=int16_t(int(mix(seed*43u+uint32_t(i)+0xb38e17abu)%65535u)-peak);
        std::fill_n(a.begin(),s.k,peak);
        std::fill_n(a.begin()+s.k,s.k,-peak);
        std::fill_n(a.begin()+2*s.k,s.k,peak);
        a[3*s.k-2]=peak-1;
        for (unsigned i=0;i<s.k;++i) {
            w[i]=peak;
            w[s.k+i]=-peak;
            w[2*s.k+i]=i<s.k/2 ? peak : -peak;
            w[3*s.k+i]=-w[2*s.k+i];
            w[4*s.k+i]=i%2 ? -peak : peak;
            w[5*s.k+i]=w[2*s.k+i];
            w[6*s.k+i]=i<s.k/2-1 ? peak : -peak;
            w[7*s.k+i]=-w[6*s.k+i];
        }
        w[6*s.k-1]=int16_t(-peak+1);
        w[7*s.k-2]=peak-1;
        w[7*s.k-1]=int16_t(-peak+2);
        w[8*s.k-2]=int16_t(-peak+1);
        w[8*s.k-1]=peak-2;
        for (unsigned row=0;row<s.m;++row) {
            for (unsigned col=0;col<s.n;++col) {
                int64_t sum=0;
                for (unsigned i=s.k;i-- > 0;) sum+=int64_t(a[size_t(row)*s.k+i])*w[size_t(col)*s.k+i];
                require(uint64_t(std::abs(sum))<=bound,"independent I64 matrix bound");
                dots[size_t(row)*s.n+col]=sum;
            }
        }
        require(dots[0]==int64_t(bound) && dots[1]==-int64_t(bound) && dots[2]==0 && dots[3]==0 && dots[4]==0 &&
                dots[5]==peak && dots[2*s.n+6]==1 && dots[2*s.n+7]==-1,"dense I16 witness changed");
    }
};

void dense_run(Shape s,unsigned pd,unsigned seed,unsigned rounds) {
    phase="dense signed I64 reference";
    const Dense f(s,seed);
    Device d(f.a.size()*sizeof(int16_t),f.w.size()*sizeof(int16_t),f.dots.size()*sizeof(float),f.dots.size()*sizeof(float));
    auto &b=d.regions;
    b[0].set(f.a.data(),b[0].bytes());
    b[1].set(f.w.data(),b[1].bytes());
    b[2].set_sentinel();
    b[6].set_scale(32767); b[7].set_scale(32767); b[8].set_scale(16383.5f); b[9].set_scale(0);
    const auto cold=now();
    phase="dense diagnostic owner";
    d.open(pd);
    std::printf("{\"event\":\"dense_config\",\"pd\":%u,\"m\":%u,\"n\":%u,\"k\":%u,\"seed\":%u,\"actual_bound\":%llu,"
                "\"open_ns\":%llu}\n",pd,s.m,s.n,s.k,seed,(unsigned long long)f.bound,(unsigned long long)(now()-cold));
    const auto linear=xdnn::Activation_t(xdnn::Activation_t::LINEAR);
    unsigned calls=0;
    bool exact=true;
    for (unsigned round=0;round<rounds;++round) {
        for (unsigned slot=0;slot<2;++slot) {
            const unsigned half=(slot+round+seed)%2;
            phase="dense original I16 submit and wait";
            b[2].reset(); b[9].reset();
            const auto start=now();
            const int rc=xdnn::fc_fusion<int16_t,int16_t,float,int16_t>(d.context,b[0].view<int16_t>(),b[1].view<int16_t>(),
                b[2].view<float>(),s.m,s.n,s.k,false,true,b[6].view<float>(),b[7+half].view<float>(),b[9].view<float>(),
                s.k,s.k,s.n,1,0,nullptr,linear);
            const auto enqueued=now();
            sdk(xpu_wait(d.stream));
            const auto end=now();
            if (rc) {
                std::printf("{\"event\":\"dense_rejected\",\"sdk_status\":%d,\"prior_calls\":%u,\"half\":%u}\n",rc,calls,half);
                sdk(rc);
            }
            ++calls;
            b[9].check(4*sizeof(float));
            const auto result=read_y<float>(b[2]);
            for (unsigned i : {0u,1u,6u,7u,8u}) b[i].check(0);
            const double scale=half ? 0.5 : 1.;
            std::vector<float> ref(f.dots.size());
            for (size_t i=0;i<ref.size();++i) ref[i]=float(double(f.dots[i])*scale);
            const auto error=compare(result,ref);
            exact&=error.changed==0;
            const auto ref_name=half?"reference-half.f32":"reference-unit.f32";
            const auto output_name=half?"half.f32":"unit.f32";
            save(ref_name,ref); save(output_name,result);
            std::printf("{\"event\":\"dense_round\",\"round\":%u,\"slot\":%u,\"half\":%u,\"changed\":%zu,"
                        "\"l2\":%.9g,\"max_abs\":%.9g,\"enqueue_ns\":%llu,\"submit_wait_ns\":%llu}\n",round,slot,half,
                        error.changed,error.l2,error.max_abs,(unsigned long long)(enqueued-start),(unsigned long long)(end-start));
            for (const size_t i : {size_t(0),size_t(1),size_t(2),size_t(3),size_t(4),size_t(5),size_t(2*s.n+6),size_t(2*s.n+7)})
                std::printf("{\"event\":\"dense_witness\",\"round\":%u,\"half\":%u,\"row\":%zu,\"col\":%zu,\"integer\":%lld,"
                            "\"reference\":%.9g,\"observed\":%.9g}\n",round,half,i/s.n,i%s.n,(long long)f.dots[i],
                            double(ref[i]),double(result[i]));
            if (!half && round+1==rounds) save("y.bin",result);
        }
    }
    phase="retire dense original owner";
    sdk(d.close());
    std::printf("{\"event\":\"dense_pass\",\"calls\":%u,\"words\":%zu,\"exact\":%s}\n",calls,size_t(calls)*f.dots.size(),exact?"true":"false");
}

}  // namespace

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc==9,"expected PD M N K ROUNDS SEED XRE XDNN");
        const auto pd=number(argv[1],1),rounds=number(argv[5],4),seed=number(argv[6],65535);
        const Shape s{number(argv[2],32),number(argv[3],128),number(argv[4],4096)};
        require(s.m==32 && s.n==128 && (s.k==32 || s.k==128 || s.k==1024 || s.k==2048 || s.k==4096) && rounds,
                "explicit dense experiment geometry");
        phase="loaded dense experiment SDK";
        check_library(dlsym(RTLD_DEFAULT,"xpu_wait"),argv[7]);
        check_library(reinterpret_cast<const void *>(&xdnn::create_context),argv[8]);
        dense_run(s,pd,seed,rounds);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"dense16 phase=%s error=%s\n",phase,e.what());
        return 1;
    }
}
