#define main format8_smoke_main
#include "check.cpp"
#undef main

namespace {

constexpr unsigned witnesses = 8;

int64_t wrap32(int64_t value) {
    const uint64_t bits = uint32_t(value);
    return bits < (uint64_t(1) << 31) ? int64_t(bits) : int64_t(bits) - (int64_t(1) << 32);
}

void run(const Shape &s, unsigned pd, unsigned seed, unsigned rounds) {
    auto fixture = Fixture<int16_t,int16_t,float>(s,seed);
    const size_t words = size_t(s.m)*s.n;
    auto &a = fixture.x;
    auto &w = fixture.w;
    std::fill_n(a.begin(),s.k,0);
    for (unsigned i = 0; i < 128; ++i) a[i] = 32767;
    a[130] = 4096; a[131] = 1;
    std::fill_n(w.begin(),size_t(witnesses)*s.k,0);
    auto at = [&](unsigned col, unsigned k) -> int16_t& { return w[size_t(col)*s.k+k]; };
    for (unsigned i=0; i<2; ++i) at(0,i)=32767;
    for (unsigned i=0; i<3; ++i) at(1,i)=32767;
    for (unsigned i=0; i<4; ++i) at(2,i)=32767;
    for (unsigned i=0; i<3; ++i) at(3,i)=-32767;
    for (unsigned i=0; i<3; ++i) at(4,i)=32767;
    for (unsigned i=64; i<67; ++i) at(4,i)=-32767;
    at(4,131)=1;
    at(5,0)=32767; at(5,1)=32767; at(5,130)=32;
    for (unsigned i=0;i<128;++i) at(6,i)=32767;
    at(7,0)=-32767; at(7,1)=-32767; at(7,130)=-32;
    std::vector<int64_t> exact(words);
    for (unsigned row=0;row<s.m;++row) {
        for (unsigned col=0;col<s.n;++col) {
            int64_t v=0;
            for (unsigned i=s.k;i-- > 0;) v+=int64_t(a[size_t(row)*s.k+i])*w[size_t(col)*s.k+i];
            if (row || col>=witnesses) require(std::abs(v)<INT32_MAX,"normal overflow control out of range");
            exact[size_t(row)*s.n+col]=v;
        }
    }
    require(exact[0]<INT32_MAX && exact[1]>INT32_MAX && exact[3]<INT32_MIN && exact[4]==1 &&
            exact[5]==int64_t(INT32_MAX)+3 && exact[6]>(int64_t(1)<<32) && exact[7]==-exact[5],"overflow witness shape changed");
    Device d(a.size()*sizeof(int16_t),w.size()*sizeof(int16_t),words*sizeof(float),words*sizeof(float));
    auto &b=d.regions;
    b[0].set(a.data(),b[0].bytes());
    b[1].set(w.data(),b[1].bytes());
    b[2].set_sentinel();
    b[6].set_scale(32767); b[7].set_scale(32767); b[8].set_scale(32767.0f*0.5f); b[9].set_scale(0);
    phase="cold I16 overflow diagnostic owner";
    d.open(pd);
    std::printf("{\"event\":\"overflow_config\",\"pd\":%u,\"m\":%u,\"n\":%u,\"k\":%u,\"seed\":%u}\n",pd,s.m,s.n,s.k,seed);
    const auto linear=xdnn::Activation_t(xdnn::Activation_t::LINEAR);
    unsigned calls=0;
    for (unsigned round=0;round<rounds;++round) {
        for (unsigned scaled=0;scaled<2;++scaled) {
            phase="guarded original I16 stress submission";
            b[2].reset(); b[9].reset();
            const int rc=xdnn::fc_fusion<int16_t,int16_t,float,int16_t>(d.context,b[0].view<int16_t>(),b[1].view<int16_t>(),
                b[2].view<float>(),s.m,s.n,s.k,false,true,b[6].view<float>(),b[7+scaled].view<float>(),b[9].view<float>(),
                s.k,s.k,s.n,1,0,nullptr,linear);
            sdk(xpu_wait(d.stream));
            sdk(rc);
            ++calls;
            const auto output=read_y<float>(b[2]);
            b[9].check(4*sizeof(float));
            for (unsigned i : {0u,1u,6u,7u,8u}) b[i].check(0);
            const double factor=scaled ? 0.5 : 1.0;
            std::vector<float> ref(words);
            for (size_t i=0;i<words;++i) ref[i]=float(double(exact[i])*factor);
            const auto controls=compare(std::vector<float>(output.begin()+witnesses,output.end()),
                                        std::vector<float>(ref.begin()+witnesses,ref.end()));
            for (unsigned i=0;i<witnesses;++i) {
                const float wrap=float(double(wrap32(exact[i]))*factor);
                const float clamp=float(double(std::clamp(exact[i],int64_t(INT32_MIN),int64_t(INT32_MAX)))*factor);
                std::printf("{\"event\":\"overflow_witness\",\"round\":%u,\"scaled\":%u,\"col\":%u,\"i64\":%lld,"
                    "\"ideal_wide\":%.9g,\"i32_wrap\":%.9g,\"i32_clamp\":%.9g,\"observed\":%.9g,"
                    "\"wide_match\":%s,\"wrap_match\":%s,\"clamp_match\":%s}\n",round,scaled,i,(long long)exact[i],
                    double(ref[i]),double(wrap),double(clamp),double(output[i]),output[i]==ref[i]?"true":"false",
                    output[i]==wrap?"true":"false",output[i]==clamp?"true":"false");
            }
            std::printf("{\"event\":\"overflow_control\",\"round\":%u,\"scaled\":%u,\"l2\":%.9g,\"changed\":%zu}\n",
                        round,scaled,controls.l2,controls.changed);
            save(scaled?"scaled.f32":"full.f32",output);
            save(scaled?"wide-reference-scaled.f32":"wide-reference.f32",ref);
            require(controls.l2<=0.000015,"ordinary control changed");
            if (!scaled && round+1==rounds) save("y.bin",output);
        }
    }
    phase="retire I16 overflow diagnostic owner";
    sdk(d.close());
    std::printf("{\"event\":\"overflow_pass\",\"calls\":%u,\"witness_count\":%u}\n",calls,witnesses*rounds*2);
}

}  // namespace

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc==9,"expected PD M N K ROUNDS SEED XRE XDNN");
        const auto pd=number(argv[1],1),rounds=number(argv[5],4),seed=number(argv[6],65535);
        const Shape s{number(argv[2],32),number(argv[3],128),number(argv[4],4096)};
        require(s.m && s.n==128 && (s.k==1024 || s.k==4096) && rounds,"overflow geometry");
        phase="identified original I16 SDK";
        check_library(dlsym(RTLD_DEFAULT,"xpu_wait"),argv[7]);
        check_library(reinterpret_cast<const void *>(&xdnn::create_context),argv[8]);
        run(s,pd,seed,rounds);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr,"overflow8 phase=%s error=%s\n",phase,error.what());
        return 1;
    }
}
