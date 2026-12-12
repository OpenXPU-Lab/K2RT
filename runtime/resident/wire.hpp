#pragma once
#include "../../backends/logical/wire.h"
#include "k2rt_tensor_pool.h"
#include "k2rt_redistribute.h"
#include <atomic>
namespace resident {
using namespace logical;
enum : uint32_t { version=0x4b545202, reserve=51, retire, write_chunk, read_chunk, execute, copy_region };
constexpr size_t chunk=4u<<20;
// IDs on the wire are logical storage IDs, never Rust lease IDs. Only the
// worker can resolve an ID and attach its generation, PD and local owner.
struct Node {
    uint32_t op;
    uint64_t id[3],offset[2],m,k,n,rs,cs;
    float alpha,beta;
};
struct Task {
    uint64_t storage,bytes,offset;
    uint32_t count;
    Node nodes[K2RT_TENSOR_MAX_NODES];
};
struct Mailbox {
    Task task;
    k2rt_tensor_pd_v1 stats;
    alignas(64) unsigned char data[chunk];
};
struct Mapping {
    Mailbox *box=nullptr;
    Mapping()=default;
    Mapping(const Mapping&)=delete;
    ~Mapping(){ if(box) munmap(box,sizeof *box); }
    void map(int fd,bool create) {
        constexpr int seals=F_SEAL_GROW|F_SEAL_SHRINK|F_SEAL_SEAL;
        REQUIRE(!box,K2RT_INVALID);
        if(create) REQUIRE(!ftruncate(fd,sizeof *box) && !fcntl(fd,F_ADD_SEALS,seals),K2RT_NOMEM);
        struct stat st{};
        REQUIRE(!fstat(fd,&st) && st.st_size==off_t(sizeof *box) &&
                fcntl(fd,F_GET_SEALS)==seals,K2RT_INVALID);
        void *addr=mmap(nullptr,sizeof *box,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        REQUIRE(addr!=MAP_FAILED,K2RT_NOMEM);
        box=static_cast<Mailbox*>(addr);
    }
};
}
