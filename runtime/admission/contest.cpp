// Reuse the exact capacity input generator, external READY barrier and writer.
#include "capacity_helpers.h"
#include "k2rt_card.h"
#include <sys/wait.h>

namespace {
bool send_mark(int fd,char c) { return send(fd,&c,1,MSG_NOSIGNAL)==1; }
char receive_mark(int fd) {
    char c=0;
    return recv(fd,&c,1,MSG_TRUNC)==1 ? c : 0;
}
bool contender(int fd) {
    char a=receive_mark(fd),b=receive_mark(fd);
    if(!((a=='0' && b=='1') || (a=='1' && b=='0'))) return false;
    k2rt_card_api_v1 api{};
    k2rt_request q{1,0,0,0,sizeof api};
    uint32_t bytes=0;
    k2rt_card *h=nullptr;
    if(k2rt_card_get_api(&q,&api,&bytes) || bytes!=sizeof api || api.open(0,&h)) return false;
    k2rt_card_info_v1 before{},after{},resident{};
    k2rt_card_receipt_v1 loaded{},audit{};
    k2rt_card_options_v1 opts{K2RT_CARD_SPLIT_N,K2RT_CARD_ANY_PD,256,K2RT_CARD_RESIDENT,{}};
    std::vector<int8_t> w(256*128,3),x(32*128,2);
    auto load=[&]{ return api.load(h,32,256,128,w.data(),w.size(),&opts); };
    if(api.info(h,&before)) { api.close(&h); return false; }
    u64 begin=now();
    int busy=load(),no_receipt=api.receipt(h,&loaded);
    u64 end=now();
    bool ok=busy==K2RT_BUSY && no_receipt==K2RT_INVALID && !api.info(h,&after) &&
            before.count==2 && !std::memcmp(&before,&after,sizeof before) &&
            send_mark(fd,'F') && send_mark(fd,'F') && receive_mark(fd)=='R' &&
            !load() && !api.receipt(h,&loaded) && loaded.operation==K2RT_CARD_LOAD &&
            loaded.plan.count==2 && !api.info(h,&resident) &&
            !api.audit(h,x.data(),x.size()) && !api.receipt(h,&audit) &&
            audit.operation==K2RT_CARD_AUDIT && audit.plan.count==2;
    int rc=api.close(&h);
    u64 done=now();
    if(!ok || rc || h) return false;
    std::ofstream csv("contention.csv");
    csv<<"pd,host,pid,bdf,busy,no_receipt,before_free,after_free,resident_free,begin,end,"
          "load_begin,load_end,audit_begin,audit_end,done,allocations,capacity,load_h2d,"
          "audit_h2d,audit_d2h,guards,launches,close\n";
    for(unsigned i=0;i<2;i++) {
        const auto &l=loaded.owners[i],&o=audit.owners[i];
        if(l.pd!=i || o.pd!=i || !o.pid || o.pid!=l.pid || l.launches || o.launches ||
           o.backing_allocs!=1 || l.backing_allocs!=1 || o.guard_checks!=12) return false;
        csv<<i<<','<<getpid()<<','<<o.pid<<','<<loaded.plan.bdf<<','<<busy<<','<<no_receipt
           <<','<<before.pds[i].free_bytes<<','<<after.pds[i].free_bytes<<','<<resident.pds[i].free_bytes
           <<','<<begin<<','<<end<<','<<loaded.begin_ns<<','<<loaded.end_ns<<','<<audit.begin_ns
           <<','<<audit.end_ns<<','<<done<<','<<l.backing_allocs<<','<<l.capacity<<','<<l.h2d_bytes
           <<','<<o.h2d_bytes<<','<<o.d2h_bytes<<','<<o.guard_checks<<','<<o.launches<<','<<rc<<'\n';
    }
    csv.close();
    return csv.good();
}

struct Coordinator {
    pid_t child;
    int fd;
    bool finish() {
        if(child<=0) return false;
        close(fd);
        int status=0;
        pid_t result;
        do { result=waitpid(child,&status,0); } while(result<0 && errno==EINTR);
        bool ok=result==child && WIFEXITED(status) && !WEXITSTATUS(status);
        child=-1;
        return ok;
    }
    ~Coordinator(){ if(child>0) finish(); }
};
int held_fill(const void* src,u64 row,uint32_t rows,uint32_t cols,float *dst) {
    int fd=static_cast<const Coordinator*>(src)->fd;
    if((row && row!=side) || !send_mark(fd,row?'1':'0') || receive_mark(fd)!='F') return K2RT_FAILED;
    return fill(nullptr,row,rows,cols,dst);
}
int handoff(void* src,const k2rt_reduce_receipt_v1 *r) {
    auto &c=*static_cast<Coordinator*>(src);
    unsigned tiles=1;
    if(!send_mark(c.fd,'R') || !c.finish()) return K2RT_FAILED;
    return ready(&tiles,r);
}
}

int main(int argc,char **argv) {
    if(argc!=2 || std::strcmp(argv[1],"0")) return 2;
    k2rt_card_reduce_api_v1 api{};
    k2rt_request q{1,0,0,0,sizeof api};
    uint32_t bytes=0;
    if(k2rt_card_reduce_get_api(&q,&api,&bytes) || bytes!=sizeof api) return 3;
    int f[2];
    if(socketpair(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0,f)) return 3;
    timeval timeout{10,0};
    for(int fd:f) if(setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof timeout)) return 3;
    pid_t pid=fork();
    if(pid<0) return 3;
    if(!pid) {
        close(f[0]);
        try { _exit(contender(f[1])?0:4); } catch(...) { _exit(5); }
    }
    close(f[1]);
    Coordinator owner{pid,f[0]};
    k2rt_reduce_request_v1 req{0,K2RT_CARD_SPLIT_M,1,0,2*side,held_fill,&owner,handoff,&owner};
    k2rt_reduce_receipt_v1 r{};
    if(api.reduce(&req,nullptr,0,&r)) return 4;
    try { save(0,r,{},nullptr); } catch(...) { return 6; }
    std::puts("PASS");
}
