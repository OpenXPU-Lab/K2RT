#include "fixture.hpp"
using namespace logical_fixture;
namespace {
void save(const char *name, const F32 &y) {
    std::ofstream out(name, std::ios::binary);
    out.write(reinterpret_cast<const char*>(y.data()), std::streamsize(y.size()*sizeof(float)));
    out.close();
    require(bool(out), name);
}
struct Card {
    k2rt_card_api_v1 api{};
    k2rt_card *handle = nullptr;
    Card() {
        k2rt_request request{1,0,0,0,sizeof api};
        uint32_t written = 0;
        check(k2rt_card_get_api(&request,&api,&written), "get_api");
        require(written == sizeof api && api.major == 1 && api.minor == 0 && api.bytes == written &&
                !api.reserved && api.open && api.load && api.run && api.receipt && api.close &&
                api.info && api.audit && api.prepare_x && api.execute && api.read_y, "card ABI");
        check(api.open(0,&handle), "open logical device 0");
    }
    ~Card() { if (handle) api.close(&handle); }
};
struct Sample {
    std::string event;
    unsigned index;
    uint64_t begin, end;
    k2rt_card_receipt_v1 receipt{};
};
class Log {
    std::vector<Sample> samples;
public:
    template<class F> void take(Card &card, const char *event, unsigned index, F fn) {
        Sample row{event,index,now(),0,{}};
        check(fn(),event);
        row.end = now();
        check(card.api.receipt(card.handle,&row.receipt), "receipt");
        require(row.receipt.plan.count >= 1 && row.receipt.plan.count <= 2, "owner count");
        samples.push_back(row);
    }
    void write() const {
        std::ofstream calls("calls.csv"), ranks("owners.csv"), plan("plan.csv");
        calls << "event,index,begin,end,op,ready,sequence,internal_begin,dispatch,gather,internal_end,max_x,max_w\n";
        ranks << "event,index,pd,pid,status,sdk,generation,stream,serial,launches,h2d,d2h,capacity,peak,pinned,allocs,up0,up1,fc0,fc1,down0,down1,guards\n";
        plan << "bdf,ordinal,axis,count,pd,m0,n0,m,n,k,x_bytes,w_bytes,y_bytes,arena,replicated,gather,cold_ns,resident_ns,compute_ns,merge_ns\n";
        const auto &p=samples.at(0).receipt.plan;
        for (unsigned i=0;i<p.count;++i) {
            const auto &s=p.shards[i];
            plan << p.bdf << ',' << p.ordinal << ',' << p.axis << ',' << p.count << ',' << s.pd
                 << ',' << s.m0 << ',' << s.n0 << ',' << s.m << ',' << s.n << ',' << p.k
                 << ',' << s.x_bytes << ',' << s.w_bytes << ',' << s.y_bytes << ',' << s.arena_bytes
                 << ',' << p.replicated_bytes << ',' << p.gather_bytes << ',' << p.cold_ns
                 << ',' << p.resident_ns << ',' << p.compute_ns << ',' << p.merge_ns << '\n';
        }
        for (const auto &s : samples) {
            const auto &r=s.receipt;
            calls << s.event << ',' << s.index << ',' << s.begin << ',' << s.end << ',' << r.operation
                  << ',' << r.output_ready << ',' << r.sequence << ',' << r.begin_ns << ',' << r.dispatch_ns
                  << ',' << r.gather_ns << ',' << r.end_ns << ',' << r.max_abs_x << ',' << r.max_abs_w << '\n';
            for (unsigned j=0;j<r.plan.count;++j) {
                const auto &o=r.owners[j];
                ranks << s.event << ',' << s.index << ',' << o.pd << ',' << o.pid << ',' << o.status
                      << ',' << o.sdk << ',' << o.generation << ',' << o.stream << ',' << o.serial
                      << ',' << o.launches << ',' << o.h2d_bytes << ',' << o.d2h_bytes << ',' << o.capacity
                      << ',' << o.peak_bytes << ',' << o.pinned_bytes << ',' << o.backing_allocs
                      << ',' << o.upload_begin << ',' << o.upload_end << ',' << o.compute_begin
                      << ',' << o.compute_end << ',' << o.download_begin << ',' << o.download_end
                      << ',' << o.guard_checks << '\n';
            }
        }
        calls.close(); ranks.close(); plan.close();
        require(calls && ranks && plan,"could not persist traces");
    }
};
int run(int argc, char **argv) {
    require(argc==7 || argc==8, "stage M N K policy rounds [budget_per_pd]");
    const std::string stage=argv[1], policy=argv[5];
    const unsigned m=number(argv[2]), n=number(argv[3]), k=number(argv[4]), rounds=number(argv[6]);
    const bool audit=stage=="audit", single=stage=="single", device=stage=="device";
    require(audit || single || device || stage=="host","unknown stage");
    require(m && m<=4096 && m%32==0 && n && n<=8192 && n%128==0 &&
            k && k<=4096 && k%128==0,"benchmark dimensions");
    require((audit && !rounds) || (single && rounds==1) || ((!single && !audit) && rounds>=2 && rounds<=16),
            "round count");
    require(uint64_t(rounds)*m*n*sizeof(float) <= (512u<<20),"benchmark host output limit");
    k2rt_card_options_v1 options{};
    options.pin_pd=K2RT_CARD_ANY_PD;
    if (policy=="pd0" || policy=="pd1") { options.policy=K2RT_CARD_SINGLE; options.pin_pd=policy.back()-'0'; }
    else if (policy=="split_n") options.policy=K2RT_CARD_SPLIT_N;
    else if (policy=="split_m") options.policy=K2RT_CARD_SPLIT_M;
    else require(policy=="auto","unknown policy");
    options.guard_bytes=(single || audit) ? 256 : 0;
    options.objective=device ? K2RT_CARD_DEVICE : K2RT_CARD_RESIDENT;
    if (argc==8) options.budgets[0]=options.budgets[1]=number(argv[7]);
    const bool defaults=policy=="auto" && stage=="host" && argc==7;
    auto w=operand(true,n,k,0);
    std::array<I8,2> x{operand(false,m,k,0),operand(false,m,k,1)};
    const size_t length=size_t(m)*n;
    std::vector<F32> y(device ? 2u : rounds);
    for (auto &out : y) out.assign(length, std::nanf(""));
    Card card;
    k2rt_card_info_v1 info{};
    check(card.api.info(card.handle,&info),"info");
    require(info.ordinal==0 && info.count==2 && info.card_count==1,"unexpected hardware topology");
    std::ofstream identity("topology.csv");
    identity << "bdf,pd,total,free,largest,generation\n";
    for (unsigned i=0;i<info.count;++i) {
        const auto &d=info.pds[i];
        identity << d.bdf << ',' << d.pd << ',' << d.total_bytes << ',' << d.free_bytes
                 << ',' << d.largest_free << ',' << d.generation << '\n';
    }
    identity.close(); require(bool(identity),"topology");
    Log log;
    log.take(card,"load",0,[&]{return card.api.load(card.handle,m,n,k,w.data(),w.size(),defaults?nullptr:&options);});
    if (audit)
        log.take(card,"audit",0,[&]{return card.api.audit(card.handle,x[0].data(),x[0].size());});
    else if (device) {
        log.take(card,"prepare",0,[&]{return card.api.prepare_x(card.handle,x[0].data(),x[0].size());});
        for (unsigned i=0;i<rounds;++i)
            log.take(card,"execute",i,[&]{return card.api.execute(card.handle);});
        log.take(card,"read",0,[&]{return card.api.read_y(card.handle,y[0].data(),length*4);});
        log.take(card,"prepare",1,[&]{return card.api.prepare_x(card.handle,x[1].data(),x[1].size());});
        log.take(card,"control",0,[&]{return card.api.execute(card.handle);});
        log.take(card,"read",1,[&]{return card.api.read_y(card.handle,y[1].data(),length*4);});
        for (unsigned i=0;i<2;++i) verify(y[i].data(),m,n,k,i);
    } else {
        for (unsigned i=0;i<rounds;++i)
            log.take(card,"run",i,[&]{return card.api.run(card.handle,x[i%2].data(),x[i%2].size(),y[i].data(),length*4);});
        for (unsigned i=0;i<rounds;++i) verify(y[i].data(),m,n,k,i%2);
    }
    check(card.api.close(&card.handle),"close");
    require(!card.handle,"owner not consumed");
    if (!audit) save("y0.bin",y[0]);
    if (y.size()>1) save("y1.bin",y[1]);
    log.write();
    std::puts("PASS logical FC");
    return 0;
}
} // namespace
int main(int argc, char **argv) {
    try { return run(argc,argv); }
    catch (const std::exception &e) { std::fprintf(stderr,"logical FC: %s\n",e.what()); return 1; }
}
