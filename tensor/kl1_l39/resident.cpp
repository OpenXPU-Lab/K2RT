#include <xpu/xdnn.h>
#define main l39_copy_prior_entry
#include "copy.cpp"
#undef main

namespace {

namespace xdnn=baidu::xpu::api;
constexpr unsigned m=32,n=128;
constexpr size_t words=size_t(m)*n;
constexpr size_t output_bytes=words*sizeof(float), scale_bytes=n*sizeof(float), max_bytes=3*64;

template<class T> std::vector<uint8_t> as_bytes(const std::vector<T> &source) {
    std::vector<uint8_t> out(source.size()*sizeof(T));
    std::memcpy(out.data(),source.data(),out.size());
    return out;
}

struct Fixture {
    std::vector<int8_t> a,w;
    std::vector<float> col,rotated,raw,ref,wrong;

    Fixture(unsigned k,unsigned seed)
        : a(size_t(m)*k),w(size_t(n)*k),col(n),rotated(n),raw(words),ref(words),wrong(words) {
        for (size_t i=0;i<a.size();++i) a[i]=int8_t(int(mix(seed+uint32_t(i)+0x31fd4bdu)%29)-14);
        for (size_t i=0;i<w.size();++i) w[i]=int8_t(int(mix(seed*29+uint32_t(i)+0x8d46b5u)%31)-15);
        for (unsigned c=0;c<n;++c) col[c]=1.f/float(1u<<(c%4));
        for (unsigned c=0;c<n;++c) rotated[c]=col[(c+1)%n];
        for (unsigned r=0;r<m;++r) for (unsigned c=0;c<n;++c) {
            int32_t acc=0;
            for (unsigned j=k;j-- > 0;) acc+=int32_t(a[size_t(r)*k+j])*int32_t(w[size_t(c)*k+j]);
            raw[size_t(r)*n+c]=float(acc);
            ref[size_t(r)*n+c]=float(acc)*col[c];
            wrong[size_t(r)*n+c]=float(acc)*rotated[c];
        }
        require(ref!=wrong,"rotated scales must affect the independent reference");
    }
};

struct Layout {
    static size_t extent(size_t bytes) { return bytes+2*pad; }
    size_t a,w,mid,y,col,max,bytes;

    explicit Layout(unsigned k) : a(0),w(a+extent(size_t(m)*k)),mid(w+extent(size_t(n)*k)),
        y(mid+extent(output_bytes)),col(y+extent(output_bytes)),max(col+extent(scale_bytes)),bytes(max+extent(max_bytes)) {}
};

struct Context {
    XPUStream stream=nullptr;
    xdnn::Context *ctx=nullptr;

    void open() {
        checked(xpu_stream_create(&stream));
        ctx=xdnn::create_context();
        require(stream && ctx && ctx->dev().type()==xdnn::kXPU1 && ctx->max_ptr_size()==4,"KL1 stream and context identity");
        ctx->set_stream(stream,false);
        checked(ctx->set_ncluster(1));
        checked(ctx->set_nsdnn(4));
        require(ctx->get_stream()==stream && ctx->ncluster()==1 && ctx->nsdnn()==4,"XDNN placement");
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

    ~Context() {
        try { close(); }
        catch (const std::exception &e) { std::fprintf(stderr,"l39 context cleanup: %s\n",e.what()); }
    }
};

void verify_max(const Slice &max,const std::vector<uint8_t> &initial) {
    std::vector<uint8_t> observed(max.initial.size());
    checked(xpu_memcpy(observed.data(),max.region.ptr(max.offset,observed.size()),observed.size(),XPU_DEVICE_TO_HOST));
    checked(xpu_wait(nullptr));
    auto allowed=initial;
    const size_t changed=128,len=4*sizeof(float);
    std::copy_n(observed.begin()+pad+changed,len,allowed.begin()+changed);
    require(max.matches(observed,allowed),"FC max handoff changed beyond its four-word assignment");
}

void resident(const Attributes &attrs,unsigned k,unsigned rounds,unsigned seed,uint64_t audited,const std::string &arm) {
    const Fixture f(k,seed);
    const Layout layout(k);
    const auto l3_budget=std::min(ceiling,attrs.l3/16);
    require(!attrs.l3_rc && attrs.l3==audited && layout.bytes<=l3_budget,"guarded compute L3 cap");
    phase="allocate per-process operands";
    const auto start=now();
    Region g(layout.bytes,XPU_MEM_MAIN),l(layout.bytes,XPU_MEM_L3);
    const auto gbase=reinterpret_cast<uintptr_t>(g.base),lbase=reinterpret_cast<uintptr_t>(l.base);
    require(gbase+g.bytes<=lbase || lbase+l.bytes<=gbase,"separate regions");
    Slice ga(g,layout.a,f.a.size(),0x65),la(l,layout.a,f.a.size(),0x86);
    Slice gw(g,layout.w,f.w.size(),0x67),lw(l,layout.w,f.w.size(),0x88);
    Slice gmid(g,layout.mid,output_bytes,0x77),lmid(l,layout.mid,output_bytes,0x99);
    Slice y(g,layout.y,output_bytes,0xa5),col(g,layout.col,scale_bytes,0xa9),max(g,layout.max,max_bytes,0x20);
    const auto a=as_bytes(f.a),w=as_bytes(f.w),column=as_bytes(f.col),rotated=as_bytes(f.rotated);
    const auto raw=as_bytes(f.raw),ref=as_bytes(f.ref),wrong=as_bytes(f.wrong);
    auto blank=std::vector<uint8_t>(output_bytes,0xff);
    std::vector<float> maxhost(max_bytes/sizeof(float),127.f);
    std::fill(maxhost.begin()+2*64/sizeof(float),maxhost.end(),0.f);
    const auto maxima=as_bytes(maxhost);
    ga.init(a); la.init(a); gw.init(w); lw.init(w); col.init(column);
    gmid.init(blank); lmid.init(blank); y.init(blank); max.init(maxima);
    ga.verify(a); la.verify(a); gw.verify(w); lw.verify(w);
    Context owner;
    phase="bind original XDNN context";
    owner.open();
    const auto setup_ns=now()-start;
    save("input-a",a); save("input-w",w); save("input-col",column); save("input-col-negative",rotated);
    save("reference-raw",raw); save("reference-final",ref); save("reference-negative",wrong);
    std::printf("{\"event\":\"resident_config\",\"pd\":%u,\"m\":%u,\"n\":%u,\"k\":%u,\"rounds\":%u,\"seed\":%u,"
                "\"l3_bytes\":%zu,\"hbm_bytes\":%zu,\"l3_budget\":%llu,\"setup_ns\":%llu}\n",
                attrs.pd,m,n,k,rounds,seed,layout.bytes,layout.bytes,(unsigned long long)l3_budget,(unsigned long long)setup_ns);
    const auto linear=xdnn::Activation_t(xdnn::Activation_t::LINEAR);
    const std::vector<int64_t> shape{m,n},factor{1,n};
    struct Route { const char *name; Slice &a,&w,&mid; };
    const std::array<Route,4> variants{{{"hbm",ga,gw,gmid},{"l3-weight",ga,lw,gmid},
                                        {"l3-mid",ga,gw,lmid},{"l3-resident",la,lw,lmid}}};
    size_t calls=0, checked_words=0;
    auto run=[&](const Route &r,unsigned round,bool control) {
        phase=r.name;
        r.mid.init(blank); y.init(blank); max.init(maxima);
        if (control) col.init(rotated);
        const auto begin=now();
        auto *fp=reinterpret_cast<float *>(max.body());
        checked(xdnn::fc_fusion<int8_t,int8_t,float,int8_t>(owner.ctx,reinterpret_cast<int8_t *>(r.a.body()),
            reinterpret_cast<int8_t *>(r.w.body()),reinterpret_cast<float *>(r.mid.body()),m,n,k,false,true,
            fp,fp+16,fp+32,k,k,n,1.f,0.f,nullptr,linear));
        const auto submitted_fc=now();
        checked(xdnn::broadcast_mul<float>(owner.ctx,reinterpret_cast<float *>(r.mid.body()),
            reinterpret_cast<float *>(col.body()),reinterpret_cast<float *>(y.body()),shape,factor));
        const auto submitted=now();
        checked(xpu_wait(owner.stream));
        const auto completed=now();
        save(std::string(r.name)+"-raw",r.mid.verify(raw));
        save(std::string(r.name)+"-final",y.verify(control?wrong:ref));
        verify_max(max,maxima);
        r.a.verify(a); r.w.verify(w); col.verify(control?rotated:column);
        std::printf("{\"event\":\"resident_arm\",\"route\":\"%s\",\"round\":%u,\"fc_submit_ns\":%llu,"
                    "\"broadcast_submit_ns\":%llu,\"submit_wait_ns\":%llu,\"waits\":1,\"words\":%zu}\n",
                    r.name,round,(unsigned long long)(submitted_fc-begin),(unsigned long long)(submitted-submitted_fc),
                    (unsigned long long)(completed-begin),2*words);
        calls+=2; checked_words+=2*words;
    };
    for (unsigned round=0;round<rounds;++round) {
        for (unsigned index=0;index<variants.size();++index) {
            const auto &r=variants[(round+seed)%2?variants.size()-1-index:index];
            if (arm=="all" || r.name==arm || std::string(r.name)=="hbm") run(r,round,false);
        }
    }
    run({"wrong-columns",ga,gw,gmid},0,true);
    owner.close();
    l.close(); g.close();
    std::printf("{\"event\":\"resident_pass\",\"calls\":%zu,\"verified_words\":%zu}\n",calls,checked_words);
}

}  // namespace

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc==10,"expected PD K ROUNDS SEED AUDITED_BYTES ARM XRE XDNN CONTRACT");
        const unsigned pd=number(argv[1],1),k=number(argv[2],2048),rounds=number(argv[3],16),seed=number(argv[4],65535);
        const auto bound=number(argv[5],UINT64_MAX);
        const std::string arm(argv[6]);
        require((k==128 || k==2048) && rounds>=2 && bound && (arm=="all" || arm=="l3-weight" || arm=="l3-mid" ||
                arm=="l3-resident") && std::string(argv[9])=="same-pd-xre-l3-clamped","scoped resident experiment");
        phase="locked SDK and device";
        linked_xre(argv[7]);
        Dl_info info{};
        require(dladdr(reinterpret_cast<const void *>(&xdnn::create_context),&info) && info.dli_fname &&
                std::filesystem::canonical(argv[8])==std::filesystem::canonical(info.dli_fname),"locked XDNN identity");
        resident(Attributes(pd),k,rounds,seed,bound,arm);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"l39 resident phase=%s error=%s\n",phase,e.what());
        return 1;
    }
}
