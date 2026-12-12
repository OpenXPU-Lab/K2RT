#define main format8_smoke_main
#include "check.cpp"
#undef main

namespace {

constexpr std::array<int16_t,7> levels{32767,32766,32760,32513,32512,30000,16383};

struct Limits {
    std::vector<int16_t> a,w;
    std::vector<int64_t> dot;
    std::vector<uint64_t> absolute;
    std::vector<float> expected;

    Limits(Shape s,unsigned seed,int16_t level,bool extrema)
        : a(size_t(s.m)*s.k),w(size_t(s.n)*s.k),dot(size_t(s.m)*s.n),
          absolute(dot.size()),expected(dot.size()) {
        const auto sample=[&](uint32_t key) {
            const int value=int(mix(key)%65535u)-32767;
            if (extrema) return int16_t(value<0 ? -level : level);
            return int16_t(std::clamp(value,-int(level),int(level)));
        };
        for (size_t i=0;i<a.size();++i) a[i]=sample(seed+uint32_t(i)+0x34158a71u);
        for (size_t i=0;i<w.size();++i) w[i]=sample(seed*43u+uint32_t(i)+0xb38e17abu);
        std::fill_n(a.begin(),s.k,level);
        std::fill_n(a.begin()+s.k,s.k,-level);
        std::fill_n(a.begin()+2*s.k,s.k,level);
        for (unsigned i=0;i<s.k;++i) {
            w[i]=level;
            w[s.k+i]=-level;
            w[2*s.k+i]=i<s.k/2 ? level : -level;
            w[3*s.k+i]=-w[2*s.k+i];
            w[4*s.k+i]=i%2 ? -level : level;
            w[5*s.k+i]=w[2*s.k+i];
            w[6*s.k+i]=i<s.k/2-1 ? level : -level;
            w[7*s.k+i]=-w[6*s.k+i];
        }
        if (!extrema) {
            a[3*s.k-2]=level-1;
            w[6*s.k-1]=-level+1;
            w[7*s.k-2]=level-1;
            w[7*s.k-1]=-level+2;
            w[8*s.k-2]=-level+1;
            w[8*s.k-1]=level-2;
        }
        std::fill_n(a.begin()+3*s.k,s.k,-level);
        std::fill_n(a.begin()+4*s.k,s.k,-level);
        a[3*s.k+7]=extrema?level:int16_t(-level+1);
        a[4*s.k+16]=extrema?level:int16_t(-level+1);
        for (unsigned col=8;col<20;++col) {
            const unsigned length=15+(col-8)%3;
            const unsigned start=(col-8)/3==3 ? 15 : (col-8)/3;
            for (unsigned i=0;i<s.k;++i)
                w[size_t(col)*s.k+i]=(i>=start && i-start<length) ? -level : level;
        }
        const auto bound=uint64_t(s.k)*level*level;
        for (unsigned row=0;row<s.m;++row) {
            for (unsigned col=0;col<s.n;++col) {
                const size_t output=size_t(row)*s.n+col;
                for (unsigned i=s.k;i-- > 0;) {
                    const int64_t product=int64_t(a[size_t(row)*s.k+i])*w[size_t(col)*s.k+i];
                    dot[output]+=product;
                    absolute[output]+=uint64_t(std::abs(product));
                }
                require(absolute[output]<=bound,"per-output absolute sum bound");
                expected[output]=float(dot[output]);
            }
        }
        const auto signed_bound=int64_t(bound);
        require(dot[0]==signed_bound && dot[1]==-signed_bound && dot[2]==0 && dot[3]==0 && dot[4]==0,
                "full same-sign or cancelling witness changed");
        if (!extrema) require(dot[5]==level && dot[2*s.n+6]==1 && dot[2*s.n+7]==-1,"near-full witness changed");
    }
};

void limits_run(Shape s,unsigned pd,unsigned seed,unsigned rounds) {
    std::vector<Limits> fixtures;
    for (const auto level:levels)
        for (const bool extrema:{false,true}) fixtures.emplace_back(s,seed,level,extrema);
    const size_t xbytes=fixtures.front().a.size()*sizeof(int16_t);
    const size_t wbytes=fixtures.front().w.size()*sizeof(int16_t);
    const size_t ybytes=fixtures.front().dot.size()*sizeof(float);
    Device d(xbytes*fixtures.size(),wbytes*fixtures.size(),ybytes,ybytes);
    auto &b=d.regions;
    std::vector<int16_t> a,w;
    for (const auto &fixture:fixtures) {
        a.insert(a.end(),fixture.a.begin(),fixture.a.end());
        w.insert(w.end(),fixture.w.begin(),fixture.w.end());
    }
    b[0].set(a.data(),b[0].bytes());
    b[1].set(w.data(),b[1].bytes());
    b[2].set_sentinel();
    b[6].set_scale(32767);
    b[7].set_scale(32767);
    b[9].set_scale(0);
    phase="open cutoff diagnostic";
    d.open(pd);
    std::printf("{\"event\":\"limit_config\",\"pd\":%u,\"m\":%u,\"n\":%u,\"k\":%u,\"seed\":%u}\n",pd,s.m,s.n,s.k,seed);
    const auto linear=xdnn::Activation_t(xdnn::Activation_t::LINEAR);
    size_t calls=0;
    for (unsigned round=0;round<rounds;++round) {
        for (size_t slot=0;slot<fixtures.size();++slot) {
            const size_t i=(round+seed)%2?fixtures.size()-1-slot:slot;
            const auto &f=fixtures[i];
            const auto level=levels[i/2];
            const char *profile=i%2?"extrema":"mixed";
            const auto prefix=std::string(profile)+"-"+std::to_string(level)+"-r"+std::to_string(round);
            phase="cutoff I16 submit wait and readback";
            b[2].reset(); b[9].reset();
            const auto begin=now();
            const int rc=xdnn::fc_fusion<int16_t,int16_t,float,int16_t>(d.context,
                b[0].view<int16_t>()+i*f.a.size(),b[1].view<int16_t>()+i*f.w.size(),
                b[2].view<float>(),s.m,s.n,s.k,false,true,b[6].view<float>(),b[7].view<float>(),b[9].view<float>(),
                s.k,s.k,s.n,1,0,nullptr,linear);
            sdk(xpu_wait(d.stream));
            const auto elapsed=now()-begin;
            sdk(rc);
            ++calls;
            b[9].check(4*sizeof(float));
            const auto observed=read_y<float>(b[2]);
            const auto error=compare(observed,f.expected);
            save((prefix+".f32").c_str(),observed);
            save((prefix+"-reference.f32").c_str(),f.expected);
            size_t issued=0;
            for (size_t j=0;j<observed.size()&&issued<12;++j) {
                if (std::memcmp(&observed[j],&f.expected[j],sizeof(float))==0) continue;
                ++issued;
                std::printf("{\"event\":\"limit_difference\",\"code\":%d,\"pattern\":\"%s\",\"round\":%u,"
                            "\"row\":%zu,\"col\":%zu,\"integer\":%lld,\"sum_abs_products\":%llu,"
                            "\"reference\":%.9g,\"observed\":%.9g,\"difference\":%.12g}\n",
                            level,profile,round,j/s.n,j%s.n,(long long)f.dot[j],(unsigned long long)f.absolute[j],
                            double(f.expected[j]),double(observed[j]),double(observed[j])-f.expected[j]);
            }
            std::printf("{\"event\":\"limit_arm\",\"code\":%d,\"pattern\":\"%s\",\"round\":%u,\"actual_k_bound\":%llu,"
                        "\"submit_wait_ns\":%llu,\"changed\":%zu,\"l2\":%.9g,\"max_abs\":%.9g}\n",
                        level,profile,round,(unsigned long long)(uint64_t(s.k)*level*level),(unsigned long long)elapsed,
                        error.changed,error.l2,error.max_abs);
        }
        for (unsigned i:{0u,1u,6u,7u}) b[i].check(0);
    }
    phase="retire cutoff diagnostic";
    sdk(d.close());
    std::printf("{\"event\":\"limit_pass\",\"calls\":%zu,\"words\":%zu}\n",calls,calls*fixtures.front().dot.size());
}

}  // namespace

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc==9,"expected PD M N K ROUNDS SEED XRE XDNN");
        const auto pd=number(argv[1],1),rounds=number(argv[5],4),seed=number(argv[6],65535);
        const Shape s{number(argv[2],32),number(argv[3],128),number(argv[4],4096)};
        require(s.m==32 && s.n==128 && (s.k==32 || s.k==128 || s.k==1024 || s.k==2048 || s.k==4096) && rounds,
                "explicit cutoff diagnostic geometry");
        phase="loaded cutoff diagnostic SDK";
        check_library(dlsym(RTLD_DEFAULT,"xpu_wait"),argv[7]);
        check_library(reinterpret_cast<const void *>(&xdnn::create_context),argv[8]);
        limits_run(s,pd,seed,rounds);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"limit16 phase=%s error=%s\n",phase,e.what());
        return 1;
    }
}
