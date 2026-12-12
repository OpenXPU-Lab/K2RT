#include "internal/owner.h"
namespace card {
static void execute(int fd,const k2rt_reduce_request_v1 &req,const Snapshot &s,
                    const k2rt_card_row_shard_v1 &sh,Report &r,Session &a,std::vector<float> &out,
                    Program program,int gate) {
    require(sh.pd==s.pd.pd && sh.chunks<=max_tiles && sh.chunks &&
            sh.rows==sh.chunks*side && sh.row0+sh.rows<=req.rows,"worker shard");
    auto &log=r.owner;
    log.pd=sh.pd;
    log.pid=getpid();
    log.page_bytes=page;
    log.total_pages=pages;
    log.initial_pages=s.used;
    require(used_pages(sh.pd)==s.used,"stale inventory");
    uint32_t written=0;
    k2rt_request br{1,0,0,0,sizeof a.b};
    checked(k2rt_buffer_get_api(&br,&a.b,&written),"buffer table");
    require(written==sizeof a.b && a.b.major==1 && !a.b.minor,"buffer ABI");
    std::vector<float> x(xb/4),y(program.output_bytes()/4);
    if(!req.audit_only) out.resize(sh.rows);
    for(unsigned i=0;i<sh.chunks;i++) {
        if(i%16==0) configure(a.groups[a.live++],a.b,log,s.pd.generation+i);
        require(used_pages(sh.pd)+514<=cap/page,"allocation headroom");
        a.reserve(2*i,xb);
        a.reserve(2*i+1,program.output_bytes());
        auto &tile=r.tiles[i];
        tile.row0=sh.row0+i*side;
        unsigned id=2*(tile.row0/side);
        guards(x.data(),xb,id,true,log);
        checked(req.fill(req.source,tile.row0,side,side,x.data()+guard/4),"fill callback");
        sha(x.data()+guard/4,payload,tile.before);
        std::fill(y.begin(),y.end(),-12345.0f);
        guards(y.data(),yb,id+1,true,log);
        if(program.affine) {
            std::fill(y.begin()+yb/4,y.end(),-23456.0f);
            guards(y.data()+yb/4,yb,id+137,true,log);
        }
        a.copy(2*i,x.data(),true);
        a.copy(2*i+1,y.data(),true);
    }
    log.resident_pages=used_pages(sh.pd);
    require(log.resident_pages>=s.used+sh.chunks*512,"missing physical HBM");
    log.filled_ns=now();
    // Keep the inherited name bound through all allocations even if the
    // parent dies. Drop it before READY, and never hold it at the GO barrier.
    checked(close(gate),"drop worker admission");
    put(fd,log);
    char command=0;
    get(fd,command);
    require(command=='G',"gate closed");
    if(!req.audit_only)
        for(unsigned i=0;i<sh.chunks;i++) a.run(i,log,program,r.edges[i]);
    put(fd,'D');
    get(fd,command);
    require(command=='R',"read gate");
    for(unsigned i=0;i<sh.chunks;i++) {
        auto &tile=r.tiles[i];
        unsigned id=2*(tile.row0/side);
        a.copy(2*i,x.data(),false);
        a.copy(2*i+1,y.data(),false);
        guards(x.data(),xb,id,false,log);
        guards(y.data(),yb,id+1,false,log);
        sha(x.data()+guard/4,payload,tile.after);
        require(!std::memcmp(tile.before,tile.after,32),"input digest");
        auto *v=y.data()+guard/4;
        if(program.affine) {
            guards(y.data()+yb/4,yb,id+137,false,log);
            sha(v,side*4,r.edges[i].intermediate);
            if(req.audit_only)
                for(unsigned j=0;j<side;j++) require(v[j]==-12345.0f,"audit intermediate");
            v+=yb/4;
        }
        sha(v,side*4,tile.output);
        if(req.audit_only) {
            for(unsigned j=0;j<side;j++) require(v[j]==(program.affine?-23456.0f:-12345.0f),"audit Y");
        } else std::copy_n(v,side,out.data()+i*side);
    }
    log.checked_ns=now();
}
[[noreturn]] void worker(int fd,unsigned pd,u64 gen,const k2rt_reduce_request_v1 &req,Program program,int gate) {
    Session session{};
    try {
        Snapshot s=discover(pd,gen);
        put(fd,s);
        k2rt_card_row_shard_v1 sh{};
        get(fd,sh);
        if(!sh.chunks) {
            checked(close(gate),"drop idle admission");
            put(fd,'I');
            std::_Exit(0);
        }
        Report report{};
        std::vector<float> out;
        execute(fd,req,s,sh,report,session,out,program,gate);
        require(session.finish(),"owner release",K2RT_RELEASE);
        put(fd,report);
        transfer(fd,out.data(),out.size()*4,true);
        std::_Exit(0);
    } catch(const Error &e) {
        std::fprintf(stderr,"rank %u %s rc=%d\n",pd,e.where,e.rc);
    } catch(...) { std::fprintf(stderr,"rank %u exception\n",pd); }
    if(session.uncertain) {
        std::fprintf(stderr,"rank %u ambiguous SDK state, no further SDK calls\n",pd);
        std::_Exit(4);
    }
    std::_Exit(session.finish()?3:5);
}
}
