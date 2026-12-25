// Linux only. Identify the objects providing the actual linked entry points.
// Read through the same device/inode as the executable VMA, never a guessed
// SDK filename. No full-library hash is taken in the timed region.
#include "host.h"
#include <sys/sysmacros.h>
#include <sys/stat.h>
#include <fstream>
#include <memory>
extern "C" {
struct evp_md_ctx_st;
struct evp_md_st;
struct engine_st;
evp_md_ctx_st *EVP_MD_CTX_new();
void EVP_MD_CTX_free(evp_md_ctx_st *);
const evp_md_st *EVP_sha256();
int EVP_DigestInit_ex(evp_md_ctx_st *,const evp_md_st *,engine_st *);
int EVP_DigestUpdate(evp_md_ctx_st *,const void *,size_t);
int EVP_DigestFinal_ex(evp_md_ctx_st *,unsigned char *,unsigned *);
}
namespace pipeline {
namespace {
std::string hex32(const uint8_t *data) {
    std::string out;
    for(unsigned i=0;i<32;++i) {
        out+="0123456789abcdef"[data[i]>>4];
        out+="0123456789abcdef"[data[i]&15];
    }
    return out;
}
std::string line_of(const char *path) {
    std::ifstream f(path);
    std::string line;
    if(!std::getline(f,line) || line.empty() || f.peek()!=EOF) return {};
    return line;
}
struct Descriptor {
    int fd;
    ~Descriptor() { if(fd>=0) close(fd); }
};
struct Cache {
    struct stat saved{};
    std::string digest;
};
bool unchanged(const struct stat &a,const struct stat &b) {
    return a.st_dev==b.st_dev && a.st_ino==b.st_ino && a.st_size==b.st_size &&
           a.st_mtim.tv_sec==b.st_mtim.tv_sec && a.st_mtim.tv_nsec==b.st_mtim.tv_nsec &&
           a.st_ctim.tv_sec==b.st_ctim.tv_sec && a.st_ctim.tv_nsec==b.st_ctim.tv_nsec;
}
std::string file_sha(int fd,off_t size) {
    std::unique_ptr<evp_md_ctx_st,decltype(&EVP_MD_CTX_free)> h(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if(!h || !EVP_DigestInit_ex(h.get(),EVP_sha256(),nullptr)) return {};
    std::vector<uint8_t> buf(1<<20);
    while(size>0) {
        ssize_t got=read(fd,buf.data(),std::min<off_t>(size,buf.size()));
        if(got<0 && errno==EINTR) continue;
        if(got<=0 || EVP_DigestUpdate(h.get(),buf.data(),got)!=1) return {};
        size-=got;
    }
    uint8_t hash[32];
    unsigned n=0;
    if(EVP_DigestFinal_ex(h.get(),hash,&n)!=1 || n!=sizeof hash) return {};
    return hex32(hash);
}
std::string mapped(uintptr_t address,const std::string &base,Cache &cache) {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while(std::getline(maps,line)) {
        unsigned long lo,hi,offset,inode;
        unsigned maj,min;
        char perms[5]{};
        int pos=0;
        if(std::sscanf(line.c_str(),"%lx-%lx %4s %lx %x:%x %lu %n",
                       &lo,&hi,perms,&offset,&maj,&min,&inode,&pos)!=7 ||
           address<lo || address>=hi) continue;
        if(!inode || perms[2]!='x' || pos<=0 || size_t(pos)>=line.size() || line[pos]!='/') return {};
        auto path=line.substr(pos);
        auto name=path.substr(path.rfind('/')+1);
        if(name!=base && name.compare(0,base.size()+1,base+".")!=0) return {};
        Descriptor f{open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW)};
        struct stat s{},after{};
        if(f.fd<0 || fstat(f.fd,&s) || !S_ISREG(s.st_mode) || s.st_size<=0 ||
           inode!=s.st_ino || major(s.st_dev)!=maj || minor(s.st_dev)!=min ||
           offset+address-lo>=uint64_t(s.st_size)) return {};
        if(!cache.digest.empty() && unchanged(cache.saved,s)) return cache.digest;
        auto sha=file_sha(f.fd,s.st_size);
        if(sha.empty() || fstat(f.fd,&after) || !unchanged(s,after)) return {};
        cache={after,sha};
        return sha;
    }
    return {};
}
bool boot_uuid(const std::string &id) {
    if(id.size()!=36) return false;
    for(unsigned i=0;i<36;i++) {
        if(i==8 || i==13 || i==18 || i==23) {
            if(id[i]!='-') return false;
        } else if(!std::strchr("0123456789abcdef",id[i])) return false;
    }
    return true;
}
}
Host inspect_host(const char *bdf) noexcept {
    try {
        // Existing contract requires single-threaded callers. Metadata and
        // the containing VMA are checked even on a process-local cache hit.
        static Cache rust,xre,xdnn;
        Host h{};
        h.bdf=bdf;
        h.build=BUILD_ID;
        h.boot_id=line_of("/proc/sys/kernel/random/boot_id");
        h.rust=mapped(uintptr_t(&k2rt_buffer_get_api),"libk2rt.so",rust);
        if(h.rust!=mapped(uintptr_t(&k2rt_card_plan_get_api),"libk2rt.so",rust)) h.rust.clear();
#ifdef K2RT_MOCK_REDUCE
        h.kind="mock";
        h.driver="FEED0001";
        h.xre=std::string(64,'1');
        h.xdnn=std::string(64,'2');
        if(const char *fault=std::getenv("INJECT");fault && !std::strcmp(fault,"unknown-driver"))
            h.driver.clear();
#else
        h.kind="device";
        h.driver=line_of("/sys/module/kunlun/srcversion");
        h.xre=mapped(uintptr_t(&xpu_device_count),"libxpurt.so",xre);
        h.xdnn=mapped(uintptr_t(&card::api::create_context),"libxpuapi.so",xdnn);
#endif
        if(!boot_uuid(h.boot_id)) h.boot_id.clear();
        if(h.driver.size()<8 || h.driver.size()>64 ||
           h.driver.find_first_not_of("0123456789ABCDEFabcdef")!=std::string::npos) h.driver.clear();
        if(h.bdf!=k2rt_admission::profile_bdf || h.driver.empty() || h.boot_id.empty() ||
           h.rust.empty() || h.xre.empty() || h.xdnn.empty()) return h;
        const std::string key="pipeline/v2/k200/0->1/host/f32/4096x4096/sum1/scale:-0.5,17/gather\n"+
            h.kind+"\n"+h.build+"\n"+h.bdf+"\n"+h.boot_id+"\n"+h.driver+"\n"+
            h.rust+"\n"+h.xre+"\n"+h.xdnn+"\n";
        card::sha(key.data(),key.size(),h.digest);
        h.available=true;
        return h;
    } catch(...) { return {}; }
}
}
