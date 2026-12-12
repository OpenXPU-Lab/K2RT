#pragma once
#include "k2rt_card_reduce.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <cerrno>
#include <sys/socket.h>
#include <unistd.h>
#include <time.h>

namespace card {
using u64 = uint64_t;
constexpr u64 side=4096, cells=side*side, payload=cells*4, guard=256;
constexpr u64 xb=payload+2*guard, yb=side*4+2*guard, unit=xb+yb;
constexpr u64 page=131072, pages=64512, cap=5ULL<<30, leave=2ULL<<30;
constexpr u64 max_tiles=64;
static_assert(sizeof(float)==4 && sizeof(void*)==8 && unit==67126272);
struct Error { const char *where; int rc; };
inline void require(bool ok,const char *what,int rc=K2RT_FAILED) {
    if(!ok) throw Error{what,rc};
}
inline void checked(int rc,const char *what) { require(!rc,what,rc); }
inline u64 now() {
    timespec t{};
    checked(clock_gettime(CLOCK_MONOTONIC,&t),"clock");
    return u64(t.tv_sec)*1000000000+t.tv_nsec;
}
inline void transfer(int fd,void *data,size_t size,bool sending) {
    auto *p=static_cast<unsigned char*>(data);
    while(size) {
        ssize_t n=sending ? send(fd,p,size,MSG_NOSIGNAL) : recv(fd,p,size,0);
        if(n<0 && errno==EINTR) continue;
        require(n>0,sending?"send":"recv");
        p+=n;
        size-=n;
    }
}
template<class T> inline void put(int fd,const T &v) {
    transfer(fd,const_cast<T*>(&v),sizeof v,true);
}
template<class T> inline void get(int fd,T &v) { transfer(fd,&v,sizeof v,false); }
struct Program {
    bool affine=false;
    float scale=0,bias=0;
    u64 vectors() const { return affine ? 2 : 1; }
    u64 output_bytes() const { return yb*vectors(); }
    u64 bytes() const { return xb+output_bytes(); }
};
static_assert(2*yb<=page);
struct Snapshot { k2rt_card_pd_v1 pd; u64 used; };
struct Report {
    k2rt_reduce_owner_v1 owner;
    k2rt_reduce_tile_v1 tiles[max_tiles];
    k2rt_reduce_edge_v1 edges[max_tiles];
};
[[noreturn]] void worker(int fd,unsigned pd,u64 generation,const k2rt_reduce_request_v1 &req,Program program,int gate);
void sha(const void *data,size_t n,uint8_t digest[32]);
}
