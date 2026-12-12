#pragma once
#include "../private.h"
#include "../../../runtime/admission/gate.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <dirent.h>
#include <sys/wait.h>
#include <vector>

namespace card {
// Forking a process with other live threads can inherit locked SDK or Rust
// state. Fail closed before opening any socket or invoking the planner.
static bool single_threaded() noexcept {
    DIR *tasks=opendir("/proc/self/task");
    if(!tasks) return false;
    unsigned count=0;
    errno=0;
    while(dirent *d=readdir(tasks)) {
        if(d->d_name[0]!='.') ++count;
    }
    int error=errno;
    return closedir(tasks)==0 && !error && count==1;
}
struct Children {
    int fd[2]{-1,-1};
    pid_t pids[2]{};
    bool finish() noexcept {
        bool ok=true;
        for(int &f:fd) if(f>=0) {
            if(close(f)) ok=false;
            f=-1;
        }
        for(pid_t &pid:pids) if(pid>0) {
            int status=0;
            pid_t r;
            do { r=waitpid(pid,&status,0); } while(r<0 && errno==EINTR);
            if(r!=pid || !WIFEXITED(status) || WEXITSTATUS(status)) ok=false;
            pid=0;
        }
        return ok;
    }
    ~Children() { finish(); }
    template<class Entry> void spawn(Entry entry) {
        for(unsigned i=0;i<2;i++) {
            int f[2];
            checked(socketpair(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0,f),"socketpair");
            fd[i]=f[0];
            pids[i]=fork();
            if(!pids[i]) {
                for(int v:fd) if(v>=0) close(v);
                entry(f[1],i);
                std::_Exit(6);
            }
            close(f[1]);
            require(pids[i]>0,"fork worker");
        }
    }
};

}
