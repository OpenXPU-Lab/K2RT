#include "k2rt_card_batch.h"
#include "../logical_fc/fixture.hpp"
using namespace logical_fixture;
#include <algorithm>
#include <set>
extern "C" unsigned char *SHA256(const unsigned char*,size_t,unsigned char*);
namespace {
std::string digest(const void *data,size_t len) {
    unsigned char bytes[32]{};
    require(SHA256(static_cast<const unsigned char*>(data),len,bytes)==bytes,"SHA256");
    std::string result;
    const char alphabet[]="0123456789abcdef";
    for(auto b:bytes) {result+=alphabet[b>>4]; result+=alphabet[b&15];}
    return result;
}
// Lossless, fixture-specific encoding of the actual FP32 result. Record the
// leading 29x31 tile plus row and column deltas from the first column/row.
// Verify the encoding against ALL device bytes before this slot is reused.
void save(std::ofstream& output,const float *y,unsigned m,unsigned n) {
    std::vector<float> data(29*31+m+n);
    auto *row=data.data()+29*31,*col=row+m;
    for(unsigned i=0;i<29;i++) std::copy_n(y+i*n,31,data.data()+31*i);
    for(unsigned i=0;i<m;i++) row[i]=y[i*n]-y[(i%29)*n];
    for(unsigned j=0;j<n;j++) col[j]=y[j]-y[j%31];
    std::vector<float> decoded(n);
    for(unsigned i=0;i<m;i++) {
        for(unsigned j=0;j<n;j++) decoded[j]=data[(i%29)*31+j%31]+row[i]+col[j];
        if(std::memcmp(y+i*n,decoded.data(),n*4)) throw std::runtime_error("lossy encoding");
    }
    output.write(reinterpret_cast<const char*>(data.data()),data.size()*4);
}
struct Card {
    k2rt_card_batch_api_v1 api{};
    k2rt_card_batch *id=nullptr;
    Card() {
        k2rt_request req{1,0,0,0,sizeof api};
        uint32_t written=0;
        check(k2rt_card_batch_get_api(&req,&api,&written),"api");
        require(written==sizeof api && api.bytes==written && api.major==1 && !api.minor &&
                !api.reserved && api.open && api.close && api.info && api.load && api.audit &&
                api.prepare_x && api.execute && api.read_y && api.receipt,"ABI");
        check(api.open(0,&id),"open");
    }
    ~Card(){ if(id) api.close(&id); }
};
struct Event {
    std::string name;
    unsigned index,mode;
    uint64_t begin=0,end=0;
    k2rt_card_batch_receipt_v1 r{};
};
struct Log {
    std::vector<Event> trace;
    template<class F> void take(Card& card,const char *name,unsigned index,unsigned mode,F fn) {
        Event event{name,index,mode};
        event.begin=now();
        auto rc=fn();
        event.end=now();
        check(rc,name);
        check(card.api.receipt(card.id,&event.r),"receipt");
        require(event.r.card.plan.count>=1 && event.r.card.plan.count<=2,"owners");
        trace.push_back(event);
    }
    void write() {
        std::ofstream calls("calls.csv"),owners("owners.csv"),plan("plan.csv");
        plan<<"bdf,ordinal,axis,count,pd,m0,n0,m,n,k,x_bytes,w_bytes,y_bytes,arena,workspace,generation\n";
        calls<<"event,index,mode,batch,begin,end,op,ready,sequence,internal_begin,dispatch,gather,internal_end,max_x,max_w\n";
        owners<<"event,index,mode,pd,pid,status,sdk,generation,stream,serial,launches,h2d,d2h,capacity,peak,pinned,allocs,up0,up1,fc0,fc1,down0,down1,guards,issued,waits,submit_ns,wait_ns\n";
        const auto& p=trace.at(0).r.card.plan;
        for(unsigned i=0;i<p.count;i++) {
            const auto& s=p.shards[i];
            plan<<p.bdf<<','<<p.ordinal<<','<<p.axis<<','<<p.count<<','<<s.pd<<','<<s.m0<<','<<s.n0
                <<','<<s.m<<','<<s.n<<','<<p.k<<','<<s.x_bytes<<','<<s.w_bytes<<','<<s.y_bytes
                <<','<<s.arena_bytes<<','<<p.workspace_bytes<<','<<p.generation<<'\n';
        }
        for(const auto& e:trace) {
            const auto& r=e.r.card;
            require(e.r.mode==(e.name=="execute"?e.mode:0),"receipt mode");
            calls<<e.name<<','<<e.index<<','<<e.mode<<','<<e.r.count<<','<<e.begin<<','<<e.end
                 <<','<<r.operation<<','<<r.output_ready<<','<<r.sequence<<','<<r.begin_ns<<','<<r.dispatch_ns
                 <<','<<r.gather_ns<<','<<r.end_ns<<','<<r.max_abs_x<<','<<r.max_abs_w<<'\n';
            for(unsigned i=0;i<p.count;i++) {
                const auto& o=r.owners[i];
                const auto& a=e.r.metrics[i];
                owners<<e.name<<','<<e.index<<','<<e.mode<<','<<o.pd<<','<<o.pid<<','<<o.status<<','<<o.sdk
                      <<','<<o.generation<<','<<o.stream<<','<<o.serial<<','<<o.launches<<','<<o.h2d_bytes
                      <<','<<o.d2h_bytes<<','<<o.capacity<<','<<o.peak_bytes<<','<<o.pinned_bytes
                      <<','<<o.backing_allocs<<','<<o.upload_begin<<','<<o.upload_end<<','<<o.compute_begin
                      <<','<<o.compute_end<<','<<o.download_begin<<','<<o.download_end<<','<<o.guard_checks
                      <<','<<a.launches<<','<<a.waits<<','<<a.submit_ns<<','<<a.wait_ns<<'\n';
            }
        }
        calls.close(); owners.close(); plan.close();
        require(calls && owners && plan,"csv");
    }
};
int run(int argc,char **argv) {
    require(argc==5,"stage M policy order");
    const std::string stage=argv[1],policy=argv[3],order=argv[4];
    unsigned m=number(argv[2]),n=m==4096?4096:256,k=m==4096?4096:128;
    bool measured=stage=="run",audit=stage=="audit";
    require((measured && (m==4096 || m==32 || m==64)) ||
            (m==32 && (audit || stage=="pair" || stage=="single")),"stage");
    require(order=="ab" || order=="ba","order");
    const unsigned count=stage=="single"?1:2;
    k2rt_card_options_v1 opts{K2RT_CARD_AUTO,K2RT_CARD_ANY_PD,measured?0u:256u,K2RT_CARD_DEVICE,{}};
    if(policy=="pd0" || policy=="pd1") {opts.policy=K2RT_CARD_SINGLE; opts.pin_pd=policy.back()-'0';}
    else if(policy=="split_n") opts.policy=K2RT_CARD_SPLIT_N;
    else if(policy=="split_m") opts.policy=K2RT_CARD_SPLIT_M;
    else require(policy=="auto","policy");
    auto w=operand(true,n,k,0);
    std::string wh=digest(w.data(),w.size());
    I8 x(size_t(count)*m*k);
    F32 y(size_t(count)*m*n);
    Card c;
    k2rt_card_info_v1 info{};
    check(c.api.info(c.id,&info),"info");
    require(!info.ordinal && info.card_count==1 && info.count==2,"topology");
    std::ofstream topology("topology.csv");
    topology<<"bdf,pd,total,free,largest,generation\n";
    for(unsigned i=0;i<2;i++) {
        const auto& d=info.pds[i];
        topology<<d.bdf<<','<<d.pd<<','<<d.total_bytes<<','<<d.free_bytes<<','<<d.largest_free<<','<<d.generation<<'\n';
    }
    topology.close(); require(bool(topology),"topology");
    Log log;
    log.trace.reserve(44);
    log.take(c,"load",0,0,[&]{return c.api.load(c.id,m,n,k,count,w.data(),w.size(),
                                    measured && policy=="auto"?nullptr:&opts);});
    std::ofstream results("outputs.csv");
    std::ofstream encoded("outputs.bin",std::ios::binary);
    results<<"index,mode,item,seed,bytes,w,x,y\n";
    std::set<std::string> xs,ys[2];
    for(unsigned r=0;r<(measured?7u:1u);r++) {
        std::string xh[2];
        for(unsigned j=0;j<count;j++) {
            auto data=operand(false,m,k,count*r+j);
            xh[j]=digest(data.data(),data.size());
            require(xs.insert(xh[j]).second,"duplicate X");
            std::copy(data.begin(),data.end(),x.begin()+j*data.size());
        }
        if(audit) {
            log.take(c,"audit",0,0,[&]{return c.api.audit(c.id,x.data(),x.size());});
            break;
        }
        for(unsigned a=0;a<(measured?2u:1u);a++) {
            const unsigned mode=measured?unsigned((order=="ab")^(a!=0)^(r%2!=0)):0;
            std::fill(y.begin(),y.end(),std::nanf(""));
            log.take(c,"prepare",r,mode,[&]{return c.api.prepare_x(c.id,x.data(),x.size());});
            log.take(c,"execute",r,mode,[&]{return c.api.execute(c.id,mode);});
            log.take(c,"read",r,mode,[&]{return c.api.read_y(c.id,y.data(),4*y.size());});
            for(unsigned j=0;j<count;j++) {
                const float *out=y.data()+size_t(j)*m*n;
                unsigned seed=count*r+j;
                verify(out,m,n,k,seed);
                auto yh=digest(out,size_t(m)*n*4);
                require(ys[mode].insert(yh).second,"duplicate Y");
                save(encoded,out,m,n);
                results<<r<<','<<mode<<','<<j<<','<<seed<<','<<size_t(m)*n*4<<','<<wh<<','<<xh[j]<<','<<yh<<'\n';
            }
        }
    }
    check(c.api.close(&c.id),"close");
    require(!c.id,"unconsumed");
    if(measured) require(ys[0]==ys[1],"sync comparison");
    results.close(); encoded.close(); require(results && encoded,"outputs");
    log.write();
    std::puts("PASS logical batch");
    return 0;
}
}
int main(int argc,char **argv) {
    try {return run(argc,argv);}
    catch(const std::exception& e) {std::fprintf(stderr,"batch: %s\n",e.what());return 1;}
}
