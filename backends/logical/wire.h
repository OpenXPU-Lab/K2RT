#pragma once
#include "k2rt_card_batch.h"
#include "../../runtime/admission/gate.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <new>
#include <time.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

namespace logical {
// Count zero names the scalar table. A peer with an earlier message layout
// must reject even the initial probe, before any load can reserve memory.
enum { probe=7, stop=8, channel=3, backing=4, magic=0x4b320201 };
struct Failure {int status, line;};
#define REQUIRE(condition,code) do { if(!(condition)) throw Failure{code,__LINE__}; } while(0)
#define CHECK(expr) do { int err_=(expr); REQUIRE(!err_,err_); } while(0)
inline uint64_t now() {
    timespec t{};
    REQUIRE(!clock_gettime(CLOCK_MONOTONIC,&t),K2RT_BACKEND);
    return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
struct Command {
    uint32_t tag=magic, op=0, pd=0, k=0, guard=0;
    uint64_t seq=0;
    k2rt_card_shard_v1 shard{};
    uint32_t count=0, mode=0;
};
struct Reply {
    uint32_t tag=magic, op=0;
    uint64_t seq=0;
    k2rt_card_pd_v1 info{};
    k2rt_card_owner_v1 owner{};
    k2rt_batch_metrics_v1 metrics{};
};
template<class T> bool send_msg(int fd,const T& obj) {
    ssize_t ret;
    do {ret=send(fd,&obj,sizeof obj,MSG_NOSIGNAL);} while(ret<0 && errno==EINTR);
    return ret==sizeof obj;
}
template<class T> bool receive(int fd,T& obj) {
    ssize_t ret;
    do {ret=recv(fd,&obj,sizeof obj,MSG_TRUNC);} while(ret<0 && errno==EINTR);
    return ret==sizeof obj && obj.tag==magic;
}
inline bool send_load(int fd,Command& c,int gate) {
    if(c.op!=K2RT_CARD_LOAD || gate<0) return false;
    iovec payload{&c,sizeof c};
    alignas(cmsghdr) unsigned char buf[CMSG_SPACE(sizeof(int))]{};
    msghdr msg{};
    msg.msg_iov=&payload;
    msg.msg_iovlen=1;
    msg.msg_control=buf;
    msg.msg_controllen=sizeof buf;
    auto *h=CMSG_FIRSTHDR(&msg);
    h->cmsg_level=SOL_SOCKET;
    h->cmsg_type=SCM_RIGHTS;
    h->cmsg_len=CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(h),&gate,sizeof gate);
    ssize_t n;
    do { n=sendmsg(fd,&msg,MSG_NOSIGNAL); } while(n<0 && errno==EINTR);
    return n==sizeof c;
}
inline bool command(int fd,Command& c,int& gate) {
    iovec payload{&c,sizeof c};
    alignas(cmsghdr) unsigned char buf[CMSG_SPACE(sizeof(int))]{};
    msghdr msg{};
    msg.msg_iov=&payload;
    msg.msg_iovlen=1;
    msg.msg_control=buf;
    msg.msg_controllen=sizeof buf;
    ssize_t n;
    do { n=recvmsg(fd,&msg,MSG_CMSG_CLOEXEC); } while(n<0 && errno==EINTR);
    if(n<0) return false;
    bool valid=n==sizeof c && c.tag==magic && !(msg.msg_flags&(MSG_TRUNC|MSG_CTRUNC));
    gate=-1;
    // Even a malformed or truncated packet may have installed descriptors.
    // Padding for one int may fit two. Linux closes excess truncated rights.
    for(auto *h=CMSG_FIRSTHDR(&msg);h;h=CMSG_NXTHDR(&msg,h)) {
        if(h->cmsg_level!=SOL_SOCKET || h->cmsg_type!=SCM_RIGHTS) {
            valid=false;
            continue;
        }
        if(h->cmsg_len!=CMSG_LEN(sizeof(int))) valid=false;
        for(size_t i=0;CMSG_LEN(i+sizeof(int))<=h->cmsg_len;i+=sizeof(int)) {
            int received;
            std::memcpy(&received,CMSG_DATA(h)+i,sizeof received);
            if(gate<0) gate=received;
            else { close(received); valid=false; }
        }
    }
    if(valid && (c.op==K2RT_CARD_LOAD ?
        k2rt_admission::Gate::matches(gate,k2rt_admission::profile_bdf) : gate<0)) return true;
    if(gate>=0) close(gate);
    gate=-1;
    return false;
}
struct Area {
    unsigned char *w=nullptr,*x=nullptr,*y=nullptr;
    size_t size=0;
    Area()=default;
    Area(const Area&)=delete;
    ~Area() {if(w) munmap(w,size);}
    void map(int fd,const k2rt_card_shard_v1& s,bool create) {
        REQUIRE(!w && s.w_bytes && s.x_bytes && s.y_bytes &&
                s.w_bytes<=INT32_MAX && s.x_bytes<=INT32_MAX &&
                s.y_bytes<=4ull*INT32_MAX,K2RT_INVALID);
        size=s.w_bytes+s.x_bytes+s.y_bytes;
        if(create) REQUIRE(!ftruncate(fd,size) &&
            !fcntl(fd,F_ADD_SEALS,F_SEAL_GROW|F_SEAL_SHRINK|F_SEAL_SEAL),K2RT_NOMEM);
        struct stat st{};
        REQUIRE(!fstat(fd,&st) && st.st_size==off_t(size) &&
                fcntl(fd,F_GET_SEALS)==(F_SEAL_GROW|F_SEAL_SHRINK|F_SEAL_SEAL),K2RT_INVALID);
        auto p=mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        REQUIRE(p!=MAP_FAILED,K2RT_NOMEM);
        w=static_cast<unsigned char*>(p);
        x=w+s.w_bytes;
        y=x+s.x_bytes;
    }
};
}
