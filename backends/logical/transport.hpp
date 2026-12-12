#pragma once
#include "wire.h"
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <memory>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unordered_map>
namespace logical {
struct Child {
    pid_t parent=getpid();
    pid_t pid=-1;
    int fd=-1, mem=-1;
    Area area;
    Child()=default;
    Child(const Child&)=delete;
    ~Child() { finish(); }
    void spawn(const std::string& path,uint32_t pd) {
        int pair[2];
        REQUIRE(!socketpair(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0,pair),K2RT_BACKEND);
        fd=pair[0];
        struct Temp {int n; ~Temp(){if(n>=0) ::close(n);}};
        Temp other{pair[1]},sock{fcntl(pair[1],F_DUPFD_CLOEXEC,5)};
        mem=memfd_create("k2rt-fc",MFD_CLOEXEC|MFD_ALLOW_SEALING);
        REQUIRE(sock.n>=0 && mem>=0,K2RT_BACKEND);
        Temp file{fcntl(mem,F_DUPFD_CLOEXEC,5)};
        REQUIRE(file.n>=0,K2RT_BACKEND);
        posix_spawn_file_actions_t actions;
        REQUIRE(!posix_spawn_file_actions_init(&actions),K2RT_BACKEND);
        char digit[]={char('0'+pd),0};
        char *args[]={const_cast<char*>(path.c_str()),digit,nullptr};
        pid_t child;
        int rc=posix_spawn_file_actions_adddup2(&actions,sock.n,channel) ||
               posix_spawn_file_actions_adddup2(&actions,file.n,backing) ||
               posix_spawn_file_actions_addclosefrom_np(&actions,5) ||
               posix_spawn(&child,path.c_str(),&actions,nullptr,args,environ);
        posix_spawn_file_actions_destroy(&actions);
        REQUIRE(!rc,K2RT_BACKEND);
        pid=child;
    }
    bool result(const Command& c,Reply& r) {
        return receive(fd,r) && r.seq==c.seq && r.op==c.op && r.owner.pid==uint32_t(pid)
                && r.owner.pd==c.pd;
    }
    bool finish() noexcept {
        bool success=true;
        // A fork child may still run thread-local destructors. It may close its
        // inherited descriptors, never stop or reap another process's worker.
        if(pid>0 && parent==getpid()) {
            Command c{};
            c.op=stop;
            Reply r{};
            success=send_msg(fd,c) && receive(fd,r) && r.op==stop &&
                    r.owner.pid==uint32_t(pid) && !r.owner.status && !r.owner.sdk;
            shutdown(fd,SHUT_RDWR);
            int status=0;
            pid_t child;
            do {child=waitpid(pid,&status,0);} while(child==-1 && errno==EINTR);
            success=success && child==pid && WIFEXITED(status) && !WEXITSTATUS(status);
            pid=-1;
        }
        if(fd>=0) ::close(fd);
        if(mem>=0) ::close(mem);
        fd=mem=-1;
        return success;
    }
};
inline uint32_t magnitude(const int8_t *a,size_t n) {
    int lo=0,hi=0;
    for(size_t i=0;i<n;++i) {
        lo=std::min(lo,int(a[i]));
        hi=std::max(hi,int(a[i]));
    }
    return uint32_t(std::max(hi,-lo));
}
struct Transport {
    pid_t host=getpid();
    Child children[2];
    k2rt_card_plan_api_v1 planner{};
    k2rt_card_receipt_v1 r{};
    uint64_t generation=now(), seq=0;
    bool failed=false,loaded=false,prepared=false;
    void start() {
        CHECK(k2rt_card_planner_v1(&planner));
        Dl_info info{};
        REQUIRE(dladdr(reinterpret_cast<void*>(&k2rt_card_get_api),&info) && info.dli_fname,K2RT_BACKEND);
        std::unique_ptr<char,decltype(&free)> resolved(realpath(info.dli_fname,nullptr),free);
        REQUIRE(resolved,K2RT_BACKEND);
        std::string path=resolved.get();
        path.resize(path.rfind('/')+1);
        path+="k2rt-card-worker";
        for(int i=0;i<2;i++) children[i].spawn(path,i);
        snapshot(nullptr);
    }
    k2rt_card_info_v1 snapshot(const uint64_t *budgets) {
        k2rt_card_pd_v1 pd[2]{};
        k2rt_card_info_v1 info{};
        Command c{};
        c.op=probe; c.seq=++seq;
        for(uint32_t i=0;i<2;i++) {
            c.pd=i;
            Reply reply{};
            auto& child=children[i];
            REQUIRE(send_msg(child.fd,c) && child.result(c,reply),K2RT_BACKEND);
            CHECK(reply.owner.status);
            pd[i]=reply.info;
            REQUIRE(pd[i].pd==i,K2RT_OWNER);
            pd[i].generation=generation;
            if(budgets && budgets[i]) {
                pd[i].free_bytes=std::min(pd[i].free_bytes,budgets[i]);
                pd[i].largest_free=std::min(pd[i].largest_free,pd[i].free_bytes);
            }
        }
        CHECK(planner.discover(pd,2,0,&info));
        REQUIRE(info.count==2 && info.card_count==1,K2RT_OWNER);
        return info;
    }
};
template<class F> int checked(F&& fn) noexcept {
    try {fn(); return 0;}
    catch(Failure e) {return e.status;}
    catch(std::bad_alloc&) {return K2RT_NOMEM;}
    catch(...) {return K2RT_BACKEND;}
}
template<class F> void hardware(Transport& c,F&& fn) {
    try {fn();} catch(Failure e) {
        c.failed=true;
        c.r.output_ready=0;
        if(e.status==K2RT_BUSY || e.status==K2RT_NOMEM) {
            std::fprintf(stderr,"terminal card hardware failure line=%d rc=%d\n",e.line,e.status);
            throw Failure{K2RT_BACKEND,e.line};
        }
        throw;
    } catch(std::bad_alloc&) {
        c.failed=true;
        c.r.output_ready=0;
        throw Failure{K2RT_BACKEND,__LINE__};
    } catch(...) {
        c.failed=true;
        c.r.output_ready=0;
        throw;
    }
}
}
