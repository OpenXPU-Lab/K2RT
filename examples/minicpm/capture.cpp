// Diagnostic-only pass-through. No kernel registration or device API calls.
// The launcher must pin the concrete provider DSO and supply a fresh sandbox.
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <map>
#include <set>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>

extern "C" unsigned char *SHA256(const unsigned char*,size_t,unsigned char*);

namespace {
using Ctx=void*;
using Init=int(*)(Ctx*,int);
using Upload=int(*)(Ctx,int,const int8_t*,const float*,int,int);
using Linear=int(*)(Ctx,int,const void*,void*,int,int,int);
using Chain=int(*)(Ctx,int,int,const void*,void*,int,int,int);
using Info=int(*)(Ctx,int*,int*,int*);
using Free=int(*)(Ctx,int);
using Close=void(*)(Ctx);
// Input/output payloads, event records (including header) and phase files
// have separate ceilings. 512 bytes exceeds every possible formatted row.
constexpr size_t limit=430ull<<20;
constexpr size_t log_limit=19ull<<20;
struct State {
    pid_t pid=getpid();
    std::thread::id tid=std::this_thread::get_id();
    void *handle=nullptr;
    Ctx ctx=nullptr;
    Upload put=nullptr;
    Linear fc=nullptr;
    Chain chain=nullptr;
    Info info=nullptr;
    Free drop=nullptr;
    Close close=nullptr;
    int dir=-1;
    FILE *log=nullptr;
    size_t written=0;
    unsigned long serial=0;
    bool failed=false;
    std::map<int,std::pair<int,int>> weights;
    std::map<std::pair<int,int>,int> first;
    std::set<std::tuple<int,int,int,int>> saved;
#ifdef K2RT_CAPTURE_ADJACENT_W6
    int adjacent_phase=0, adjacent_rows=0;
#endif
    ~State() {
        if(log) std::fclose(log);
        if(dir>=0) ::close(dir);
        if(handle) ::dlclose(handle);
    }
    bool owns() const {return pid==getpid() && tid==std::this_thread::get_id() && !failed;}
    template<class F> void get(F& f,const char *name) {
        f=reinterpret_cast<F>(dlsym(handle,name));
        if(!f) throw 1;
    }
    std::string digest(const void *data,size_t n) {
        unsigned char h[32];
        if(!SHA256(static_cast<const unsigned char*>(data),n,h)) throw 2;
        char s[65];
        for(int i=0;i<32;++i) std::snprintf(s+2*i,3,"%02x",h[i]);
        return s;
    }
    void save(unsigned long seq,const char *suffix,const void *ptr,size_t n) {
        if(n>limit-written) throw 3;
        char name[64];
        std::snprintf(name,sizeof name,"%lu.%s",seq,suffix);
        int fd=openat(dir,name,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
        if(fd<0) throw 4;
        size_t offset=0;
        while(offset<n) {
            ssize_t count=write(fd,static_cast<const char*>(ptr)+offset,n-offset);
            if(count<0 && errno==EINTR) continue;
            if(count<=0) {::close(fd);throw 5;}
            offset+=size_t(count);
        }
        if(::close(fd)) throw 6;
        written+=n;
    }
    int phase() {
        int fd=openat(dir,"phase",O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        if(fd<0 && errno==ENOENT) return 0;
        if(fd<0) throw 7;
        char v[2]{};
        ssize_t count=read(fd,v,2);
        if(::close(fd) || count!=1 || v[0]<'0' || v[0]>'9') throw 8;
        return v[0]-'0';
    }
    void event(char op,int a,int b,int m,int n,int k,const void *x,size_t xb,const void *y,size_t yb,int rc) {
        if(serial+2>log_limit/512) throw 10;
        const int group=phase();
        const bool weight=op=='W';
#ifdef K2RT_EVENTS_ONLY
        constexpr bool keep=false;
#else
        // The pinned release uploads a never-used, different head as id 1.
        // Store only the effective head (id 170), never substitute the first.
        bool representative=n==130560 ? a==170 :
            first.at(weights.at(a))==a && (!b || first.at(weights.at(b))==b);
        bool adjacent_qkv=false;
#ifdef K2RT_CAPTURE_ADJACENT_W6
        if(a==6 && n==2560 && k==2048) {
            if(op=='W') representative=true;
            adjacent_qkv=op=='F' && adjacent_phase>0 && adjacent_phase==group && adjacent_rows==m;
        }
#endif
        const bool keep=!rc && (adjacent_qkv || (representative &&
            (weight || (group>0 && m<=80 && saved.emplace(group,a,b,m).second))));
#ifdef K2RT_CAPTURE_ADJACENT_W6
        const bool adjacent_mlp=keep && op=='G' && a==4 && b==5 && (m==1 || m==8);
        adjacent_phase=adjacent_mlp ? group : 0;
        adjacent_rows=adjacent_mlp ? m : 0;
#endif
#endif
        ++serial;
        if(keep) {
            save(serial,weight?"w":"x",x,xb);
            save(serial,weight?"mx":"y",y,yb);
        }
        const auto sx=digest(x,xb);
        const auto sy=rc ? std::string("-") : digest(y,yb);
        const int len=std::fprintf(log,"%lu\t%d\t%c\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%s\t%zu\n",
            serial,group,op,a,b,m,n,k,rc,int(keep),sx.c_str(),sy.c_str(),written);
        if(len<0 || len>512 || std::fflush(log)) throw 9;
    }
};
template<class F> int run(State *s,F fn) noexcept {
    if(!s || !s->owns()) return -881;
    try {
        int rc=fn();
        if(rc) s->failed=true;
        return rc;
    } catch(...) { s->failed=true; return -882; }
}
}
extern "C" int k200_w8a16_init(void **out,int pd) {
    if(!out || pd!=1) return -883;
    State *s=nullptr;
    try {
        const char *lib=std::getenv("K2RT_CAPTURE_PROVIDER");
        const char *path=std::getenv("K2RT_CAPTURE_DIR");
        if(!lib || !path || *lib!='/' || *path!='/' || mkdir(path,0700)) return -884;
        s=new State;
        s->dir=open(path,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
        if(s->dir<0) throw 1;
        int fd=openat(s->dir,"events.tsv",O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
        if(fd<0) throw 1;
        s->log=fdopen(fd,"w");
        if(!s->log) {close(fd);throw 1;}
        if(std::fprintf(s->log,"seq\tphase\top\tid\tsecond\tm\tn\tk\trc\tkeep\tx_sha256\ty_sha256\tsaved_bytes\n")<0 ||
           std::fflush(s->log)) throw 1;
        s->handle=dlopen(lib,RTLD_NOW|RTLD_LOCAL);
        if(!s->handle) throw 1;
        Init init;
        s->get(init,"k200_w8a16_init");
        s->get(s->put,"k200_w8a16_upload_weight");
        s->get(s->fc,"k200_w8a16_fc");
        s->get(s->chain,"k200_w8a16_mlp_chain");
        s->get(s->info,"k200_w8a16_ctx_info");
        s->get(s->drop,"k200_w8a16_free_weight");
        s->get(s->close,"k200_w8a16_shutdown");
        if(init(&s->ctx,pd) || !s->ctx) throw 1;
        *out=s;
        return 0;
    } catch(...) {delete s;return -885;}
}
extern "C" int k200_w8a16_ctx_info(State *s,int *p,int *c,int *d) {
    return run(s,[&]{return s->info(s->ctx,p,c,d);});
}
extern "C" int k200_w8a16_upload_weight(State *s,int id,const int8_t *w,const float *mx,int n,int k) {
    return run(s,[&] {
        if(id<=0 || !w || !mx || (!((n==2560 || n==2048 || n==12288 || n==130560) && k==2048)
           && !(n==2048 && k==6144))) return -886;
        if(!s->weights.emplace(id,std::make_pair(n,k)).second) return -887;
        s->first.emplace(std::make_pair(n,k),id);
        int rc=s->put(s->ctx,id,w,mx,n,k);
        s->event('W',id,0,0,n,k,w,size_t(n)*k,mx,4ull*n,rc);
        return rc;
    });
}
extern "C" int k200_w8a16_fc(State *s,int id,const void *x,void *y,int m,int n,int k) {
    return run(s,[&]{
        if(!x || !y || m<1 || m>512 || s->weights.at(id)!=std::make_pair(n,k)) return -888;
        int rc=s->fc(s->ctx,id,x,y,m,n,k);
        s->event('F',id,0,m,n,k,x,2ull*m*k,y,2ull*m*n,rc);
        return rc;
    });
}
extern "C" int k200_w8a16_mlp_chain(State *s,int a,int b,const void *x,void *y,int m,int k,int n) {
    return run(s,[&] {
        if(!x || !y || m<1 || m>64 || k!=2048 || n!=6144 ||
           s->weights.at(a)!=std::make_pair(2*n,k) || s->weights.at(b)!=std::make_pair(k,n)) return -889;
        int rc=s->chain(s->ctx,a,b,x,y,m,k,n);
        s->event('G',a,b,m,n,k,x,2ull*m*k,y,2ull*m*k,rc);
        return rc;
    });
}
extern "C" int k200_w8a16_free_weight(State *s,int id) {
    return run(s,[&]{return s->drop(s->ctx,id);});
}
#ifndef K2RT_CAPTURE_NO_TIMING
// All three optional introspection methods queried by the release bridge.
// No procedure is emulated when the concrete provider lacks a symbol.
extern "C" int k200_w8a16_timing(State *s,double *out,int n) {
    return run(s,[&]{int (*f)(Ctx,double*,int);s->get(f,"k200_w8a16_timing");return f(s->ctx,out,n);});
}
extern "C" int k200_w8a16_timing_chain(State *s,double *out,int n) {
    return run(s,[&]{int (*f)(Ctx,double*,int);s->get(f,"k200_w8a16_timing_chain");return f(s->ctx,out,n);});
}
extern "C" int k200_w8a16_timing_reset(State *s) {
    return run(s,[&]{int (*f)(Ctx);s->get(f,"k200_w8a16_timing_reset");return f(s->ctx);});
}
#endif
extern "C" void k200_w8a16_shutdown(State *s) {
    if(s && s->pid==getpid() && s->tid==std::this_thread::get_id()) {
        s->close(s->ctx);
        delete s;
    }
}
