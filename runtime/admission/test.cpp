// Run only via test.sh. CPU mock workers, Linux processes and real Rust owners.
#include "../../backends/logical/wire.h"
#include "k2rt_card_reduce.h"
#include <cassert>
#include <cstdlib>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <vector>
#include <thread>
using namespace k2rt_admission;
using namespace logical;

static void packet_tests() {
    Gate g;
    assert(g.acquire("0000:00:20.0")==K2RT_INVALID);
    assert(g.acquire("0000:00:01.8")==K2RT_INVALID);
    assert(g.acquire("0000:0A:01.1")==K2RT_INVALID);
    assert(!g.acquire(profile_bdf));
    int pair[2],received=-1;
    assert(!socketpair(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0,pair));
    Command c{};
    c.op=K2RT_CARD_LOAD;
    assert(send_load(pair[0],c,g.fd()) && !g.release());
    assert(g.acquire(profile_bdf)==K2RT_BUSY); // fd is still in transit
    assert(command(pair[1],c,received) && received>=0);
    assert(fcntl(received,F_GETFD)==FD_CLOEXEC && g.acquire(profile_bdf)==K2RT_BUSY);
    assert(!close(received));
    auto reject=[&](const char (&bdf)[13],unsigned count,unsigned bytes,int op,unsigned tag) {
        assert(!g.acquire(bdf));
        struct { Command c; int extra; } payload{};
        payload.c.op=op;
        payload.c.tag=tag;
        iovec vec{&payload,bytes};
        msghdr msg{};
        msg.msg_iov=&vec; msg.msg_iovlen=1;
        alignas(cmsghdr) unsigned char buf[CMSG_SPACE(8*sizeof(int))]{};
        if(count) {
            msg.msg_control=buf; msg.msg_controllen=CMSG_SPACE(count*sizeof(int));
            auto *h=CMSG_FIRSTHDR(&msg);
            h->cmsg_type=SCM_RIGHTS; h->cmsg_level=SOL_SOCKET;
            h->cmsg_len=CMSG_LEN(count*sizeof(int));
            for(unsigned i=0;i<count;i++) {
                int fd=g.fd();
                std::memcpy(CMSG_DATA(h)+i*sizeof(int),&fd,sizeof fd);
            }
        }
        assert(sendmsg(pair[0],&msg,MSG_NOSIGNAL)==bytes && !g.release());
        assert(!command(pair[1],c,received) && received<0);
        assert(!g.acquire(bdf) && !g.release()); // no stray installed descriptors
    };
    for(int n:{0,2,8}) reject(profile_bdf,n,sizeof c,K2RT_CARD_LOAD,magic);
    for(int n:{-1,1}) reject(profile_bdf,1,sizeof c+n,K2RT_CARD_LOAD,magic);
    reject(profile_bdf,1,sizeof c,probe,magic);
    reject(profile_bdf,1,sizeof c,K2RT_CARD_LOAD,magic-1);
    reject("0000:02:00.0",1,sizeof c,K2RT_CARD_LOAD,magic);
    close(pair[0]); close(pair[1]);
    std::puts("PASS queued rights, CLOEXEC, missing, excess, truncated, wrong BDF/op/version");
}

static k2rt_card_api_v1 fc{};
static k2rt_card_reduce_api_v1 cap{};
static int progress,resume;
static void signal_byte(int fd,char c) { assert(write(fd,&c,1)==1); }
static char read_byte(int fd) { char c=0; assert(read(fd,&c,1)==1); return c; }
static int fill(const void*,uint64_t row,uint32_t m,uint32_t n,float *dst) {
    if(!row && std::getenv("HOLD_CAP")) {
        signal_byte(progress,'A');
        assert(read_byte(resume)=='G');
    }
    std::fill_n(dst,m*n,3.f);
    return 0;
}
static int at_ready(void*,const k2rt_reduce_receipt_v1* r) {
    assert(r->plan.count==2 && !r->go_ns);
    signal_byte(progress,'R');
    char c=read_byte(resume);
    assert(c=='C' || c=='G');
    return c=='G'?0:K2RT_FAILED;
}
static void reduce(int expected) {
    k2rt_reduce_request_v1 q{0,K2RT_CARD_SPLIT_M,0,0,8192,fill,nullptr,at_ready,nullptr};
    k2rt_reduce_receipt_v1 r{};
    std::vector<float> y(q.rows,-99);
    assert(cap.reduce(&q,y.data(),y.size()*4,&r)==expected);
    assert(std::all_of(y.begin(),y.end(),[&](float v){return v==(expected?-99:12288);}));
    assert(expected?!r.go_ns:bool(r.go_ns));
}
struct Fc {
    k2rt_card *h=nullptr;
    Fc(){ assert(!fc.open(0,&h)); }
    int load() {
        std::vector<int8_t> w(256*128,3);
        k2rt_card_options_v1 opt{K2RT_CARD_SPLIT_N,K2RT_CARD_ANY_PD,0,K2RT_CARD_DEVICE,{}};
        return fc.load(h,32,256,128,w.data(),w.size(),&opt);
    }
    void hot() {
        std::vector<int8_t> x(32*128,2);
        std::vector<float> y(32*256);
        assert(!fc.run(h,x.data(),x.size(),y.data(),y.size()*4));
        assert(!fc.prepare_x(h,x.data(),x.size()));
        assert(!fc.execute(h) && !fc.read_y(h,y.data(),y.size()*4));
        for(float f:y) assert(f==768);
        k2rt_card_receipt_v1 r{};
        assert(!fc.receipt(h,&r) && r.output_ready);
        for(auto &owner:r.owners) assert(owner.launches==2 && owner.backing_allocs==1);
    }
    void finish(int rc=0) { assert(fc.close(&h)==rc && !h); }
};
static void check_status(pid_t pid,bool killed=false) {
    int status=0;
    assert(waitpid(pid,&status,0)==pid);
    if(killed) assert(WIFSIGNALED(status) && WTERMSIG(status)==SIGKILL);
    else assert(WIFEXITED(status) && WEXITSTATUS(status)==0);
}
enum Case { FC_OK, FC_DIED, FC_LOST_WORKER, CAP_OK, CAP_DIED, CAP_CANCEL };
static void contest(Case test) {
    bool is_fc=test<=FC_LOST_WORKER;
    bool crash=test==FC_DIED || test==CAP_DIED;
    auto pid=fork();
    assert(pid>=0);
    if(!pid) {
        assert(!setenv(is_fc?"HOLD_FC":"HOLD_CAP","1",1));
        if(is_fc) {
            Fc h;
            if(test==FC_LOST_WORKER) {
                assert(h.load()==K2RT_BACKEND);
                k2rt_card_receipt_v1 r{};
                assert(!fc.receipt(h.h,&r) && !r.output_ready && r.owners[0].status);
                h.finish(K2RT_RELEASE);
            } else {
                assert(!h.load());
                h.hot();
                h.finish();
            }
        } else reduce(test==CAP_CANCEL?K2RT_FAILED:0);
        _exit(0);
    }
    assert(read_byte(progress)=='A');
    if(crash) { assert(!kill(pid,SIGKILL)); check_status(pid,true); }
    Gate g;
    assert(g.acquire(profile_bdf)==K2RT_BUSY && !g.acquire("0000:02:00.0"));
    Fc second;
    assert(second.load()==K2RT_BUSY);
    reduce(K2RT_BUSY);
    signal_byte(resume,test==FC_LOST_WORKER?'X':'G');
    if(!is_fc && !crash) {
        assert(read_byte(progress)=='R');
        assert(!second.load()); // resident workers still held at READY
        second.hot();
        signal_byte(resume,test==CAP_CANCEL?'C':'G');
    }
    if(crash) {
        // The orphaned workers are reparented to this subreaper. Reap only
        // the two orphans. The second FC handle still has its own children.
        int status=0;
        for(int i=0;i<2;++i) {
            assert(waitpid(-1,&status,0)>0 && WIFEXITED(status) && WEXITSTATUS(status)!=0);
        }
    } else check_status(pid);
    if(is_fc || crash) {
        assert(!second.load());
        second.hot();
    }
    second.finish();
    Gate unlocked;
    assert(!unlocked.acquire(profile_bdf));
    std::printf("PASS %s vs FC + reduce, second BDF, retry, %s\n",is_fc?"FC":"reduce",
        crash?"host SIGKILL during allocation":test==FC_LOST_WORKER?"missing worker ack":
        test==CAP_CANCEL?"cancel after READY":"normal");
}

int main() {
    assert(!prctl(PR_SET_CHILD_SUBREAPER,1));
    k2rt_request q{1,0,0,0,sizeof fc};
    uint32_t written=0;
    assert(!k2rt_card_get_api(&q,&fc,&written));
    q.table_capacity=sizeof cap;
    assert(!k2rt_card_reduce_get_api(&q,&cap,&written));
    assert(!mkfifo("progress",0600) && !mkfifo("resume",0600));
    progress=open("progress",O_RDWR|O_CLOEXEC);
    resume=open("resume",O_RDWR|O_CLOEXEC);
    assert(progress>=0 && resume>=0);
    packet_tests();
    for(auto test:{FC_OK,FC_DIED,FC_LOST_WORKER,CAP_OK,CAP_DIED,CAP_CANCEL}) contest(test);
    Fc first,second;
    assert(!first.load());
    Gate g;
    assert(!g.acquire(profile_bdf));
    assert(second.load()==K2RT_BUSY);
    std::thread other([]{Fc third; assert(third.load()==K2RT_BUSY); third.finish();});
    other.join();
    first.hot();
    assert(!g.release() && !second.load());
    first.finish(); second.finish();
    std::puts("PASS hot run/prepare/execute/read while locked, two handles and multiple threads");
}
