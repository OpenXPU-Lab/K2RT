#define main l39_copy_prior_entry
#include "copy.cpp"
#undef main

namespace {

constexpr size_t payload=4096,extent=payload+2*pad;

void disjoint(const Region &live,Region &newest) {
    const auto a=reinterpret_cast<uintptr_t>(live.base);
    const auto b=reinterpret_cast<uintptr_t>(newest.base);
    if (a+live.bytes<=b || b+newest.bytes<=a) return;
    std::printf("{\"event\":\"l3_live_overlap\",\"same_base\":%s}\n",a==b?"true":"false");
    // The controller will retain the fault receipt. One well-defined SDK
    // handle is freed and the process owner reaps any ambiguous handle.
    newest.base=nullptr;
    throw std::runtime_error("two live L3 allocation ranges overlap");
}

std::vector<uint8_t> bytes(unsigned seed,unsigned generation) {
    std::vector<uint8_t> out(payload);
    for (size_t i=0;i<out.size();++i) out[i]=uint8_t(mix(seed*57+uint32_t(i)+generation*0x43c18f9bu));
    return out;
}

void run(const Attributes &attrs,unsigned seed,uint64_t prior) {
    require(!attrs.l3_rc && attrs.l3==prior && 2*extent<=std::min(ceiling,attrs.l3/16),"same-PD bounded L3 budget");
    phase="first bounded L3 owner";
    Region a(extent,XPU_MEM_L3);
    Slice first(a,0,payload,0xa9);
    const auto one=bytes(seed,1),two=bytes(seed,2),three=bytes(seed,3);
    require(one!=two && one!=three && two!=three,"independent allocation fingerprints");
    first.init(one);
    phase="second simultaneous owner";
    Region b(extent,XPU_MEM_L3);
    disjoint(a,b);
    Slice second(b,0,payload,0x54);
    second.init(two);
    save("first-live",first.verify(one));
    save("second-live",second.verify(two));
    checked(xpu_wait(nullptr));
    const auto former=reinterpret_cast<uintptr_t>(a.base);
    a.close();
    save("second-after-release",second.verify(two));
    phase="new owner beside still-live allocation";
    Region c(extent,XPU_MEM_L3);
    disjoint(b,c);
    Slice newest(c,0,payload,0xe1);
    newest.init(three);
    save("second-after-reuse",second.verify(two));
    save("third-live",newest.verify(three));
    const bool reused=former==reinterpret_cast<uintptr_t>(c.base);
    checked(xpu_wait(nullptr));
    c.close(); b.close();
    std::printf("{\"event\":\"l3_alias_pass\",\"pd\":%u,\"seed\":%u,\"span\":%zu,\"max_live_bytes\":%zu,"
                "\"reused_retired_base\":%s,\"verified_bytes\":%zu}\n",
                attrs.pd,seed,extent,2*extent,reused?"true":"false",5*payload);
}

}  // namespace

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc==5,"expected PD SEED PRIOR_BYTES XRE");
        linked_xre(argv[4]);
        run(Attributes(number(argv[1],1)),number(argv[2],65535),number(argv[3],UINT64_MAX));
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"l39 alias phase=%s error=%s\n",phase,e.what());
        return 1;
    }
}
