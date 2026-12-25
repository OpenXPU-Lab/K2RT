#pragma once
// Only injected into the CPU mock FC build, never into a production worker.
#ifndef K2RT_TEST_WORKER
#error "CPU mock only"
#endif
#include <xpu/runtime.h>
#include <fcntl.h>
#include <unistd.h>
inline int pause_allocation(void **p,uint64_t n,int kind) {
    if(!pd_value && std::getenv("HOLD_FC")) {
        int fd=open("progress",O_WRONLY|O_CLOEXEC);
        assert(fd>=0 && write(fd,"A",1)==1 && !close(fd));
        fd=open("resume",O_RDONLY|O_CLOEXEC);
        char c=0;
        assert(fd>=0 && read(fd,&c,1)==1 && !close(fd));
        if(c=='X') _exit(17);
        assert(c=='G');
    }
    return xpu_malloc(p,n,kind);
}
#define xpu_malloc pause_allocation
