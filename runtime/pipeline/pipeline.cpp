#include "pipeline.h"
#include "../../tensor/card_reduce/internal/owner.h"
#include "../../tensor/card_reduce/internal/children.h"
#include <array>
#include "host.inc"

namespace pipeline {
using namespace card;
using Request=k2rt_stage_request_v1;
using Receipt=k2rt_stage_receipt_v1;
using Owner=k2rt_reduce_owner_v1;
using Tile=k2rt_stage_tile_v1;
using Sample=k2rt_stage_sample_v1;
using Vector=std::array<float,side>;
constexpr u64 bytes=sizeof(Vector);
static_assert(bytes==16384 && K2RT_STAGE_LIMIT<=16);
constexpr unsigned local=K2RT_STAGE_LOCAL,pipe_mode=K2RT_STAGE_PIPE;
constexpr Program graph{true,-0.5f,17.f};

static bool same(const void *a,const void *b) { return std::memcmp(a,b,32)==0; }
static bool calibrated(const Sample *s,unsigned n,const Host &host) {
    if(!host.available) return false;
    const auto *key=host.digest;
    uint8_t zero[32]{};
    if(n<2 || !s || !s->go_ns || same(s->inputs,zero) || same(s->outputs,zero)) return false;
    for(unsigned i=0;i<4;i++) {
        const auto &v=s[i];
        const u64 edge=v.mode==pipe_mode ? n*bytes : 0;
        if((v.mode!=local && v.mode!=pipe_mode) || v.tiles!=n ||
            v.objective!=K2RT_STAGE_GATHER || v.transport!=K2RT_CARD_HOST ||
            v.edge_d2h!=edge || v.edge_h2d!=edge || v.go_ns>=v.gathered_ns ||
            (i && v.go_ns<=s[i-1].gathered_ns) || !same(v.profile,key) ||
            !same(v.inputs,s->inputs) || !same(v.outputs,s->outputs)) return false;
    }
    return s[0].mode!=s[1].mode && s[0].mode==s[3].mode && s[1].mode==s[2].mode;
}
static bool faster(const Sample *s) {
    for(unsigned i : {0u,2u}) {
        const auto &p=s[i+(s[i].mode==local)],&l=s[i+(s[i].mode!=local)];
        using Wide=__uint128_t;
        if(Wide(p.gathered_ns-p.go_ns)*100>Wide(l.gathered_ns-l.go_ns)*95) return false;
    }
    return true;
}

struct Job {
    unsigned first=0, count=0, mode=0;
    bool sink=false;
    bool source() const { return mode==pipe_mode && !sink; }
    unsigned slots() const { return sink?2:count; }
    unsigned allocations() const { return sink?2:count*2; }
    u64 sizes() const { return sink?4*yb:count*(source()?unit:graph.bytes()); }
    u64 min_pages() const { return sink?2:count*512; }
    u64 budget() const { return sink?2:count*514; }
};
struct Packet {
    Tile t;
    Vector data;
};
struct Audit { uint8_t before[32],after[32]; };
using Audits=std::array<Audit,K2RT_STAGE_LIMIT>;

static void initial(const Request &req,const Job &j,const Snapshot &s,Session &a,
                    Owner &o,Audits &audit,std::vector<float> &x) {
    unsigned pd=s.pd.pd;
    require(used_pages(pd)==s.used && s.used+j.budget()<=cap/page,"allocation snapshot");
    o.pd=pd;
    o.pid=getpid();
    o.initial_pages=s.used;
    o.page_bytes=page;
    o.total_pages=pages;
    uint32_t written=0;
    k2rt_request br{1,0,0,0,sizeof a.b};
    checked(k2rt_buffer_get_api(&br,&a.b,&written),"buffer table");
    require(written==sizeof a.b && a.b.major==1 && !a.b.minor,"buffer ABI");
    configure(a.groups[a.live++],a.b,o,s.pd.generation);
    if(!j.sink) x.resize(xb/4);
    const auto &q=req.graph.input;
    for(unsigned i=0;i<j.slots();i++) {
        require(used_pages(pd)+(j.sink?1:514)<=cap/page,"physical headroom");
        unsigned tile=j.first+i,id=2*tile;
        if(!j.sink) {
            a.reserve(2*i,xb);
            guards(x.data(),xb,id,true,o);
            checked(q.fill(q.source,tile*side,side,side,x.data()+guard/4),"input callback");
            sha(x.data()+guard/4,payload,audit[i].before);
            a.copy(2*i,x.data(),true);
        }
        unsigned index=j.sink?i:2*i+1;
        u64 len=j.source()?yb:2*yb;
        a.reserve(index,len);
        std::vector<float> y(len/4,-12345.f);
        guards(y.data(),yb,id+1,true,o);
        if(!j.source()) {
            std::fill(y.begin()+yb/4,y.end(),-23456.f);
            guards(y.data()+yb/4,yb,id+137,true,o);
        }
        a.copy(index,y.data(),true);
    }
    o.resident_pages=used_pages(pd);
    require(o.resident_pages>=s.used+j.min_pages(),"missing HBM");
    o.filled_ns=now();
}

static void produce(Session &a,unsigned i,Owner &o,Packet &p,bool audit) {
    auto &t=p.t;
    t.submit_ns=now();
    k2rt_reduce_edge_v1 ignored{};
    if(!audit) a.run(i,o,{},ignored);
    t.reduce_wait_ns=audit?now():o.last_wait_ns;
    u64 prior=o.d2h_bytes;
    a.uncertain=true;
    checked(a.b.download(a.groups[0].handle,a.buffers[2*i+1].id,guard,p.data.data(),bytes),"stage D2H");
    a.uncertain=false;
    t.downloaded_ns=now();
    t.edge_d2h=o.d2h_bytes-prior;
    require(t.edge_d2h==bytes,"stage D2H bytes");
    sha(p.data.data(),bytes,t.intermediate);
}
static void consume(Session &a,Owner &o,Packet &p,bool audit) {
    auto &t=p.t;
    auto &g=a.groups[0];
    auto id=a.buffers[t.slot].id;
    uint8_t digest[32];
    sha(p.data.data(),bytes,digest);
    require(same(digest,t.intermediate) && t.forwarded_ns>=t.downloaded_ns &&
            t.downloaded_ns>=t.reduce_wait_ns && t.edge_d2h==bytes,"stage packet");
    u64 prior=o.h2d_bytes;
    a.uncertain=true;
    checked(a.b.upload(g.handle,id,guard,p.data.data(),bytes),"stage H2D");
    a.uncertain=false;
    t.uploaded_ns=now();
    t.edge_h2d=o.h2d_bytes-prior;
    require(t.edge_h2d==bytes && t.uploaded_ns>=t.forwarded_ns,"stage H2D bytes");
    if(audit) return;
    u64 y=0,z=0;
    checked(a.b.view(g.handle,id,guard,bytes,&y),"read view");
    checked(a.b.view(g.handle,id,yb+guard,bytes,&z),"write view");
    require(z==y+yb,"independent output");
#ifdef K2RT_MOCK_REDUCE
    // The upstream mock expects a *local* reduce producer. Bind its watched
    // address only after checking a complete upload into this PD's own grant.
    require(!edge_address && !pending && !std::memcmp(reinterpret_cast<void*>(y),p.data.data(),bytes),
            "mock destination payload");
    edge_address=y;
#endif
    t.scale_submit_ns=now();
    if(!o.launches) o.first_submit_ns=t.scale_submit_ns;
    a.uncertain=true;
    checked(api::scale<float>(g.ctx,reinterpret_cast<const float*>(y),
            reinterpret_cast<float*>(z),side,true,graph.scale,graph.bias),"stage scale");
    require(g.ctx->get_stream()==g.stream,"scale stream");
    checked(xpu_wait(g.stream),"scale wait");
    a.uncertain=false;
    t.scale_wait_ns=o.last_wait_ns=now();
    ++o.launches;
}
static void collect(Session &a,const Job &j,unsigned i,Owner &o,Packet &p,bool audit) {
    auto &t=p.t;
    unsigned id=2*(j.sink?t.slot:t.tile);
    std::array<float,2*yb/4> y{};
    a.copy(j.sink?t.slot:2*i+1,y.data(),false);
    guards(y.data(),yb,id+1,false,o);
    guards(y.data()+yb/4,yb,id+137,false,o);
    float *mid=y.data()+guard/4,*out=mid+yb/4;
    if(j.sink) require(!std::memcmp(mid,p.data.data(),bytes),"destination intermediate");
    else sha(mid,bytes,t.intermediate);
    if(audit) for(unsigned k=0;k<side;k++)
        require(mid[k]==-12345.f && out[k]==-23456.f,"audit sentinels");
    std::copy_n(out,side,p.data.data());
    sha(out,bytes,t.output);
    t.read_ns=now();
}
static void dispatch(int fd,const Request &req,const Job &j,Session &a,Owner &o,Audits &audit,
                     std::vector<float> &x) {
    const bool dry=req.graph.input.audit_only;
    std::array<std::array<uint8_t,32>,K2RT_STAGE_LIMIT> mids{};
    for(unsigned i=0;i<j.count;i++) {
        Packet p{};
        auto &t=p.t;
        if(j.sink) {
            get(fd,p);
            require(t.tile==i && t.producer==0 && t.consumer==1 && t.slot==i%2,"slot sequence");
            consume(a,o,p,dry);
        } else {
            t.tile=j.first+i;
            t.producer=o.pd;
            t.consumer=j.source()?1:o.pd;
            t.slot=j.source()?i%2:i;
            if(j.source()) {
                if(i>=2) {
                    unsigned done=0;
                    get(fd,done);
                    require(done==i-2,"return slot credit");
                }
                produce(a,i,o,p,dry);
                std::memcpy(mids[i].data(),t.intermediate,32);
            } else if(!dry) {
                t.submit_ns=now();
                k2rt_reduce_edge_v1 e{};
                a.run(i,o,graph,e);
                t.reduce_wait_ns=e.reduce_wait_ns;
                t.scale_submit_ns=e.scale_submit_ns;
                t.scale_wait_ns=e.scale_wait_ns;
                require(!e.inter_node_d2h_bytes && !e.inter_node_h2d_bytes,"unexpected migration");
            }
        }
        if(!j.source()) collect(a,j,i,o,p,dry);
        put(fd,p);
    }
    char cmd=0;
    get(fd,cmd);
    require(cmd=='R',"tail barrier");
    if(!j.sink) for(unsigned i=0;i<j.count;i++) {
        a.copy(2*i,x.data(),false);
        guards(x.data(),xb,2*(j.first+i),false,o);
        sha(x.data()+guard/4,payload,audit[i].after);
        require(same(audit[i].before,audit[i].after),"input changed");
        if(j.source()) {
            std::array<float,yb/4> y{};
            a.copy(2*i+1,y.data(),false);
            guards(y.data(),yb,2*i+1,false,o);
            uint8_t digest[32];
            sha(y.data()+guard/4,bytes,digest);
            require(same(digest,mids[i].data()),"retained source changed");
        }
    }
    o.checked_ns=now();
}
[[noreturn]] static void rank(int fd,unsigned pd,u64 gen,int gate,const Request &req) {
    Session a{};
    Owner o{};
    try {
        auto s=discover(pd,gen);
        put(fd,s);
        Job j{};
        get(fd,j);
        checked(j.first+j.count<=req.graph.input.rows/side?0:K2RT_OWNER,"job bounds");
        Audits audit{};
        std::vector<float> x;
        if(j.count) initial(req,j,s,a,o,audit,x);
        checked(close(gate),"worker admission");
        put(fd,o);
        if(j.count) {
            char command=0;
            get(fd,command);
            require(command=='G',"go");
            dispatch(fd,req,j,a,o,audit,x);
            require(a.finish(),"close owner",K2RT_RELEASE);
            put(fd,audit);
            put(fd,o);
        }
        std::_Exit(0);
    } catch(const Error &e) {
        std::fprintf(stderr,"pipeline PD%u %s rc=%d\n",pd,e.where,e.rc);
    } catch(...) { std::fprintf(stderr,"pipeline PD%u exception\n",pd); }
    if(a.uncertain) {
        std::fprintf(stderr,"PD%u ambiguous SDK state, no further SDK calls\n",pd);
        std::_Exit(4);
    }
    std::_Exit(a.finish()?3:5);
}
#include "coordinator.inc"
