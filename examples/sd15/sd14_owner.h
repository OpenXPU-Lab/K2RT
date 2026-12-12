// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace sd14 {
inline bool armed=false;
[[noreturn]] inline void hold(const char *message) {
    std::fprintf(stderr,"SD14_OWNER_HELD %s\n",message);
    std::fflush(stderr);
    for (;;) pause();
}
inline void require(bool ok,const char *message) {
    if(ok)return;
    if(armed)hold(message);
    throw std::runtime_error(message);
}
inline void sdk_failure(const char *op,int rc) {
    if(!rc)return;
    std::fprintf(stderr,"SD14_SDK_ERROR %s rc=%d\n",op,rc);
    require(false,op);
}
inline void check_locks() {
    struct stat opened[2]{};
    for(int i=0;i<2;++i) {
        const auto fd_name=i?"SD14_LOCK2_FD":"SD14_LOCK1_FD";
        const auto path_name=i?"SD14_LOCK2_PATH":"SD14_LOCK1_PATH";
        const char *number=std::getenv(fd_name),*path=std::getenv(path_name);
        require(number && *number && path && *path,"W53 requires inherited hardware leases");
        char *end=nullptr;
        errno=0;
        long fd=std::strtol(number,&end,10);
        struct stat live{};
        require(!errno && end && !*end && fd>=3 && fd<=1048576 &&
                !fstat(static_cast<int>(fd),&opened[i]) && !stat(path,&live) &&
                S_ISREG(opened[i].st_mode) && opened[i].st_ino==live.st_ino && opened[i].st_dev==live.st_dev,
                "W53 inherited hardware lease identity");
    }
    require(opened[0].st_dev!=opened[1].st_dev || opened[0].st_ino!=opened[1].st_ino,
            "W53 requires two distinct leases");
}
}
