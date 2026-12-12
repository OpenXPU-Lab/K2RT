#pragma once

#include "k2rt.h"
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

// Cooperative, non-blocking, Linux only. No device or quota state lives here.
// All holders (including queued SCM_RIGHTS records) refer to the same socket.
// Dropping the final reference releases the name, never the physical memory.
namespace k2rt_admission {
inline constexpr char profile_bdf[]="0000:01:00.0";
class __attribute__((visibility("hidden"))) Gate {
    int fd_=-1;
    static socklen_t key(sockaddr_un &addr,const char (&bdf)[13]) noexcept {
        if(bdf[12] || bdf[4]!=':' || bdf[7]!=':' || bdf[10]!='.' ||
           bdf[8]>'1' || bdf[11]>'7') return 0;
        for(unsigned i=0;i<12;++i) {
            if(i==4 || i==7 || i==10) continue;
            char c=bdf[i];
            if(!(c>='0' && c<='9') && !(c>='a' && c<='f')) return 0;
        }
        addr.sun_family=AF_UNIX;
        int n=std::snprintf(addr.sun_path+1,sizeof(addr.sun_path)-1,
                            "k2rt.hbm.v1.%u.%s",unsigned(geteuid()),bdf);
        if(n<=0 || size_t(n)>=sizeof(addr.sun_path)-1) return 0;
        return offsetof(sockaddr_un,sun_path)+1+n;
    }
public:
    Gate()=default;
    Gate(const Gate&)=delete;
    Gate& operator=(const Gate&)=delete;
    ~Gate() { release(); }
    int fd() const noexcept { return fd_; }
    int release() noexcept {
        int old=fd_;
        fd_=-1;
        return old>=0 && close(old) ? K2RT_RELEASE : K2RT_OK;
    }
    int acquire(const char (&bdf)[13]) noexcept {
        sockaddr_un addr{};
        auto len=key(addr,bdf);
        if(!len || fd_>=0) return K2RT_INVALID;
        fd_=socket(AF_UNIX,SOCK_DGRAM|SOCK_CLOEXEC,0);
        if(fd_<0) return K2RT_BACKEND;
        if(!bind(fd_,reinterpret_cast<sockaddr*>(&addr),len)) return K2RT_OK;
        int rc=errno==EADDRINUSE ? K2RT_BUSY : K2RT_BACKEND;
        return release()==K2RT_OK ? rc : K2RT_RELEASE;
    }
    static bool matches(int fd,const char (&bdf)[13]) noexcept {
        sockaddr_un expected{},actual{};
        auto len=key(expected,bdf);
        socklen_t bytes=sizeof actual;
        int type=0;
        socklen_t size=sizeof type;
        return len && !getsockopt(fd,SOL_SOCKET,SO_TYPE,&type,&size) && type==SOCK_DGRAM &&
               !getsockname(fd,reinterpret_cast<sockaddr*>(&actual),&bytes) &&
               bytes==len && !std::memcmp(&actual,&expected,len);
    }
};
}
