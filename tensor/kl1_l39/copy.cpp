#include <xpu/runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t pad=4096;
constexpr uint64_t ceiling=1u<<20;
const char *phase="arguments";

void require(bool ok,const char *why) {
    if (!ok) throw std::runtime_error(why);
}

void checked(int rc) {
    if (rc) throw std::runtime_error("XRE status "+std::to_string(rc));
}

uint64_t now() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

uint64_t number(const char *str,uint64_t cap) {
    const std::string s(str);
    require(!s.empty() && std::all_of(s.begin(),s.end(),[](char c){return c>='0'&&c<='9';}),"decimal parameter");
    const auto value=std::stoull(s);
    require(value<=cap,"parameter out of scope");
    return value;
}

void linked_xre(const char *expected) {
    Dl_info info{};
    require(dladdr(dlsym(RTLD_DEFAULT,"xpu_malloc"),&info) && info.dli_fname &&
            std::filesystem::canonical(expected)==std::filesystem::canonical(info.dli_fname),"locked XRE identity");
}

struct Attributes {
    unsigned pd;
    uint64_t main=0,l3=0;
    int main_rc=0,l3_rc=0;

    explicit Attributes(unsigned device) : pd(device) {
        int count=-1,current=-1;
        uint64_t pci=0,model=0;
        checked(xpu_device_count(&count));
        checked(xpu_set_device(pd));
        checked(xpu_current_device(&current));
        checked(xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,pd));
        checked(xpu_device_get_attr(&model,XPUATTR_MODEL,pd));
        require(count==2 && current==int(pd) && pci==0x100 && model==0,"locked K200 device identity");
        main_rc=xpu_device_get_attr(&main,XPUATTR_MEM_MAIN_CAPACITY,pd);
        l3_rc=xpu_device_get_attr(&l3,XPUATTR_MEM_L3_CAPACITY,pd);
        std::printf("{\"event\":\"l3_attributes\",\"pd\":%u,\"count\":%d,\"main_raw\":%llu,\"l3_raw\":%llu,"
                    "\"main_rc\":%d,\"l3_rc\":%d,\"pci\":%llu,\"model\":%llu}\n",
                    pd,count,(unsigned long long)main,(unsigned long long)l3,main_rc,l3_rc,
                    (unsigned long long)pci,(unsigned long long)model);
    }
};

struct Region {
    size_t bytes;
    void *base=nullptr;

    Region(size_t size,XPUMemoryKind kind) : bytes(size) {
        checked(xpu_malloc(&base,bytes,kind));
        const uintptr_t start=reinterpret_cast<uintptr_t>(base);
        if (!start || start%64 || start>UINTPTR_MAX-bytes || start>>32!=(start+bytes-1)>>32) {
            if (base) checked(xpu_free(base));
            base=nullptr;
            throw std::runtime_error("guarded allocation aperture");
        }
        std::printf("{\"event\":\"l3_alloc\",\"kind\":%d,\"bytes\":%zu,\"alignment\":64,\"aperture\":%llu}\n",
                    int(kind),bytes,(unsigned long long)(start>>32));
    }
    Region(const Region &)=delete;
    Region &operator=(const Region &)=delete;

    uint8_t *ptr(size_t offset,size_t size) const {
        require(size<=bytes && offset<=bytes-size,"range outside owned allocation");
        return reinterpret_cast<uint8_t *>(reinterpret_cast<uintptr_t>(base)+offset);
    }

    void close() {
        const auto p=base;
        base=nullptr;
        if (p) checked(xpu_free(p));
    }

    ~Region() {
        if (base && xpu_free(base)) std::fprintf(stderr,"l39 cleanup free failed\n");
    }
};

struct Slice {
    const Region &region;
    size_t offset, size;
    std::vector<uint8_t> initial;

    Slice(const Region &r,size_t at,size_t payload,uint8_t guard)
        : region(r),offset(at),size(payload),initial(payload+2*pad,guard) {}

    uint8_t *body() const { return region.ptr(offset+pad,size); }

    void init(const std::vector<uint8_t> &data) {
        require(data.size()==size,"payload length");
        std::copy(data.begin(),data.end(),initial.begin()+pad);
        checked(xpu_memcpy(region.ptr(offset,initial.size()),initial.data(),initial.size(),XPU_HOST_TO_DEVICE));
        checked(xpu_wait(nullptr));
    }

    std::vector<uint8_t> verify(const std::vector<uint8_t> &data) const {
        std::vector<uint8_t> received(initial.size());
        checked(xpu_memcpy(received.data(),region.ptr(offset,received.size()),received.size(),XPU_DEVICE_TO_HOST));
        checked(xpu_wait(nullptr));
        require(matches(received,data),"guard or full payload changed");
        return std::vector<uint8_t>(received.begin()+pad,received.begin()+pad+size);
    }

    bool matches(const std::vector<uint8_t> &readback,const std::vector<uint8_t> &data) const {
        return readback.size()==initial.size() && data.size()==size &&
            std::equal(initial.begin(),initial.begin()+pad,readback.begin()) &&
            std::equal(data.begin(),data.end(),readback.begin()+pad) &&
            std::equal(initial.end()-pad,initial.end(),readback.end()-pad);
    }
};

uint32_t mix(uint32_t value) {
    value=(value^(value>>16))*0x7feb352du;
    value=(value^(value>>15))*0x846ca68bu;
    return value^(value>>16);
}

void save(const std::string &folder,const std::vector<uint8_t> &bytes) {
    std::filesystem::create_directories(folder);
    std::ofstream out(folder+"/y.bin",std::ios::binary|std::ios::trunc);
    out.write(reinterpret_cast<const char *>(bytes.data()),bytes.size());
    out.close();
    require(out.good(),"archive full payload");
}

uint64_t transfer(void *dst,const void *src,size_t bytes,XPUMemcpyKind kind) {
    const auto began=now();
    checked(xpu_memcpy(dst,src,bytes,kind));
    checked(xpu_wait(nullptr));
    return now()-began;
}

void sample(const char *route,unsigned round,size_t bytes,uint64_t t,uint64_t t2=0) {
    std::printf("{\"event\":\"l3_sample\",\"route\":\"%s\",\"round\":%u,\"bytes\":%zu,"
                "\"ns\":%llu,\"second_ns\":%llu}\n",route,round,bytes,(unsigned long long)t,(unsigned long long)t2);
}

void move(const Attributes &attrs,const std::string &profile,size_t bytes,unsigned rounds,unsigned seed,uint64_t audited) {
    const size_t slot=bytes+2*pad,total=slot*2;
    require(!attrs.l3_rc && attrs.l3==audited && total<=std::min(ceiling,attrs.l3/16),"same-source bounded L3 capacity");
    require(bytes && bytes%pad==0,"page-aligned experimental span");
    const auto began=now();
    phase="bounded main allocation";
    Region main(total,XPU_MEM_MAIN);
    phase="bounded L3 allocation";
    Region l3(total,XPU_MEM_L3);
    const uintptr_t a=reinterpret_cast<uintptr_t>(main.base), b=reinterpret_cast<uintptr_t>(l3.base);
    require(a+total<=b || b+total<=a,"memory-kind allocation overlap");
    std::printf("{\"event\":\"l3_placement\",\"l3_bytes\":%zu,\"hbm_bytes\":%zu,\"l3_budget\":%llu,"
                "\"allocation_ns\":%llu}\n",total,total,(unsigned long long)std::min(ceiling,attrs.l3/16),
                (unsigned long long)(now()-began));
    Slice a0(main,0,bytes,0x5a),a1(main,slot,bytes,0x78),b0(l3,0,bytes,0x94),b1(l3,slot,bytes,0xd1);
    std::vector<uint8_t> input(bytes), blank(bytes,0x36), readback(bytes);
    for (size_t i=0;i<bytes;++i) input[i]=uint8_t(mix(seed+uint32_t(i)+0xc7f4113eu));
    a0.init(blank); a1.init(blank); b0.init(blank); b1.init(blank);
    a0.verify(blank); a1.verify(blank); b0.verify(blank); b1.verify(blank);
    auto wrong=a0.initial;
    wrong[pad+bytes/2]^=1;
    require(!a0.matches(wrong,blank),"payload negative control");
    wrong=a0.initial;
    wrong.back()^=1;
    require(!a0.matches(wrong,blank),"canary negative control");
    save("reference",input);
    size_t checks=0;
    for (unsigned round=0;round<rounds;++round) {
        for (unsigned i=0;i<2;++i) {
            const bool local=(round+seed+i)%2;
            auto &dst=local?b0:a0;
            const char *name=local?"host-l3":"host-hbm";
            phase=name;
            dst.init(blank);
            const auto h2d=transfer(dst.body(),input.data(),bytes,XPU_HOST_TO_DEVICE);
            const auto d2h=transfer(readback.data(),dst.body(),bytes,XPU_DEVICE_TO_HOST);
            require(readback==input,"explicit H2D and D2H payload");
            save(name,dst.verify(input));
            ++checks;
            sample(name,round,bytes,h2d,d2h);
        }
        if (profile=="place") continue;
        struct Pair { Slice &src; Slice &dst; const char *name; };
        const std::array<Pair,4> pairs{{{a0,a1,"hbm-hbm"},{a0,b1,"hbm-l3"},
                                       {b0,a1,"l3-hbm"},{b0,b1,"l3-l3"}}};
        for (unsigned i=0;i<pairs.size();++i) {
            const auto &r=pairs[(round+seed)%2?pairs.size()-1-i:i];
            phase=r.name;
            r.dst.init(blank);
            const auto t=transfer(r.dst.body(),r.src.body(),bytes,XPU_DEVICE_TO_DEVICE);
            save(r.name,r.dst.verify(input));
            r.src.verify(input);
            ++checks;
            sample(r.name,round,bytes,t);
        }
        phase="hbm-l3-hbm";
        a1.init(blank); b1.init(blank);
        const auto first=transfer(b1.body(),a0.body(),bytes,XPU_DEVICE_TO_DEVICE);
        const auto second=transfer(a1.body(),b1.body(),bytes,XPU_DEVICE_TO_DEVICE);
        save("hbm-l3-hbm",a1.verify(input));
        b1.verify(input); a0.verify(input);
        ++checks;
        sample(phase,round,bytes,first,second);
    }
    phase="drain and release";
    checked(xpu_wait(nullptr));
    l3.close(); main.close();
    std::printf("{\"event\":\"l3_pass\",\"profile\":\"%s\",\"rounds\":%u,\"seed\":%u,"
                "\"checks\":%zu,\"verified_bytes\":%zu,\"negative\":2}\n",profile.c_str(),rounds,seed,checks,checks*bytes);
}

}  // namespace

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc==8,"expected PROFILE PD KIB ROUNDS SEED AUDITED_BYTES XRE");
        const std::string profile(argv[1]);
        const unsigned pd=number(argv[2],1), kb=number(argv[3],256), rounds=number(argv[4],8), seed=number(argv[5],65535);
        const uint64_t bound=number(argv[6],UINT64_MAX);
        require(profile=="audit" || profile=="place" || profile=="move","profile");
        phase="check loaded XRE";
        linked_xre(argv[7]);
        phase="query device capacities";
        const Attributes attrs(pd);
        if (profile=="audit") {
            require(kb==0 && rounds==0 && bound==0,"audit may not allocate");
            std::printf("{\"event\":\"l3_audit\",\"pd\":%u,\"seed\":%u,\"allocations\":0}\n",pd,seed);
        } else {
            require((kb==4 || kb==64 || kb==256) && rounds>=2 && bound,"bounded data profile");
            move(attrs,profile,size_t(kb)*1024,rounds,seed,bound);
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr,"l39 phase=%s error=%s\n",phase,error.what());
        return 1;
    }
}
