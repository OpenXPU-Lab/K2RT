// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace k2rt46_eval {
// One graph, one M1 layer call per consecutive GDN layer from L0 onward.
// Hooks run under the existing graph Runtime mutex. Configure in an isolated
// single-request process and arm only after the warmup is complete.
class Capture {
public:
    struct Record {
        FILE* stream=nullptr;
        unsigned layer=0;
        Record()=default;
        Record(FILE* f,unsigned i) : stream(f),layer(i) {}
        Record(const Record&)=delete;
        Record(Record&& r) noexcept : stream(r.stream),layer(r.layer) { r.stream=nullptr; }
        ~Record() { if (stream) std::fclose(stream); }
    };
    Record begin(unsigned layer,unsigned rows,const float* x,const float* r,const float* s) {
        if (done_) return {};
        if (directory_.empty()) {
            const auto* p=std::getenv("K2RT46_GDN_CAPTURE");
            if (!p || !*p) { done_=true; return {}; }
            directory_=p;
            const auto* size=std::getenv("K2RT46_GDN_CAPTURE_LAYERS");
            if (size) {
                if (!std::strcmp(size,"3")) limit_=3;
                else if (std::strcmp(size,"30")) throw std::runtime_error("GDN capture layer limit");
            }
        }
        if (!started_) {
            if (layer || rows!=1) return {};
            const auto arm=directory_+"/arm";
            const auto claimed=directory_+"/claimed";
            if (::link(arm.c_str(),claimed.c_str())!=0) {
                if (errno==ENOENT) return {};
                throw std::runtime_error("GDN capture arm already claimed or unavailable");
            }
            started_=true;
        }
        if (rows!=1 || layer!=expected_layer_)
            throw std::runtime_error("GDN capture graph interrupted");
        char tag[32];
        std::snprintf(tag,sizeof(tag),"/l%02u.gdn",layer);
        Record record{create(directory_+tag),layer};
        const uint8_t magic[8]={'G','D','N','4','6','E','1',0};
        const uint32_t header[]={layer,rows,2048,24576,524288};
        bytes(record.stream,magic,sizeof(magic));
        bytes(record.stream,header,sizeof(header));
        bytes(record.stream,x,8192);
        bytes(record.stream,r,98304);
        bytes(record.stream,s,2097152);
        return record;
    }
    void finish(Record& record,const float* y,const float* r,const float* s) {
        if (!record.stream) return;
        bytes(record.stream,y,8192);
        bytes(record.stream,r,98304);
        bytes(record.stream,s,2097152);
        FILE* f=record.stream;
        record.stream=nullptr;
        if (std::fclose(f)!=0) throw std::runtime_error("GDN capture close");
        ++expected_layer_;
        if (expected_layer_%4==3) ++expected_layer_;
        if (++count_==limit_) {
            Record index{create(directory_+"/complete"),record.layer};
            if (std::fprintf(index.stream,"GDN46E1 %u %u\n",limit_,record.layer)<0)
                throw std::runtime_error("GDN capture completion");
            f=index.stream;
            index.stream=nullptr;
            if (std::fclose(f)!=0) throw std::runtime_error("GDN capture completion close");
            done_=true;
        }
    }
private:
    static FILE* create(const std::string& file) {
        const int fd=::open(file.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600);
        if (fd<0) throw std::runtime_error("GDN capture open");
        FILE* out=::fdopen(fd,"wb");
        if (!out) {
            ::close(fd);
            throw std::runtime_error("GDN capture stream");
        }
        return out;
    }
    static void bytes(FILE* file,const void* data,std::size_t size) {
        if (!data || std::fwrite(data,1,size,file)!=size)
            throw std::runtime_error("GDN capture write");
    }
    std::string directory_;
    unsigned limit_=30,count_=0,expected_layer_=0;
    bool started_=false,done_=false;
};
} // namespace k2rt46_eval
