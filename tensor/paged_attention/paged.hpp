#pragma once
#include "../../runtime/kv_cache/paged.hpp"
#include <cstring>
#include <numeric>

namespace k2rt::paged_q8 {
using kv::require;
using Bytes=std::vector<uint8_t>;

// This object lives with a single layer, sequence and owner generation.
// The caller owns storage in ONE PD and waits for every write and submit.
// No address from the host or a peer PD is ever embedded in the page table.
class Cache {
    static constexpr unsigned head=272, pitch=576;
    const unsigned page, groups, pairs;
    const std::vector<uint32_t> map;
    unsigned used=0;
    bool ready=false, poisoned=false;
    static void validate(const uint8_t *p) {
        for(unsigned b=0;b<8;++b,p+=34) {
            unsigned h=p[0]+256u*p[1];
            require(h<0x7c00 || h==0x8000,"bad Q8_0 scale");
            for(unsigned i=2;i<34;++i) require(p[i]!=128,"bad Q8_0 lane");
        }
    }
    size_t table_size() const {return ((map.size()+15)&~size_t(15))*4;}
public:
    Cache(unsigned page,unsigned groups,unsigned heads_per_group,std::vector<uint32_t> physical)
        : page(page), groups(groups), pairs(heads_per_group/2), map(std::move(physical)) {
        static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__ && sizeof(float)==4,"little endian");
        require(page && page<=256 && !map.empty() && map.size()<=200192/page &&
                groups && groups<=4 && pairs && pairs<=4 && heads_per_group==pairs*2,"geometry");
        std::vector<bool> seen(map.size());
        for(auto slot:map) {
            require(slot<map.size() && !seen[slot],"bad physical slot");
            seen[slot]=true;
        }
    }
    Cache(const Cache &)=delete;
    Cache &operator=(const Cache &)=delete;
    size_t capacity() const {return page*map.size();}
    size_t arena_size() const {return table_size()+capacity()*groups*pitch;}
    unsigned committed() const {return used;}
    void truncate(unsigned keep) {
        require(!poisoned && keep<=used,"rollback");
        used=keep;
    }

    // A bounded synchronous writer receives byte offset, source and length.
    // Only the newly appended K,V are interleaved, without changing Q8_0 bits.
    template<class Write>
    void append(const kv::Table &src,Write write) {
        require(!poisoned && src.used>used && src.used<=capacity() && src.used<=src.limit &&
                src.row_bytes==groups*head && src.page_size && src.pages.size()==1+(src.used-1)/src.page_size,
                "invalid append");
        poisoned=true;
        if(!ready) {
            Bytes ids(table_size());
            std::memcpy(ids.data(),map.data(),map.size()*4);
            require(write(0,ids.data(),ids.size()),"page table upload");
            ready=true;
        }
        for(unsigned pos=used;pos<src.used;) {
            unsigned take=std::min<unsigned>(page-pos%page,src.used-pos);
            for(unsigned h=0;h<groups;++h) {
                Bytes rows(take*pitch);
                for(unsigned i=0;i<take;++i) {
                    auto &p=src.pages.at((pos+i)/src.page_size);
                    size_t r=(pos+i)%src.page_size;
                    uint8_t *dst=rows.data()+i*pitch;
                    for(auto s:{p.k,p.v}) {
                        require(s.ptr && s.length>=src.row_bytes && s.stride>=src.row_bytes &&
                                r<=(s.length-src.row_bytes)/s.stride,"short source span");
                        auto in=s.ptr+r*s.stride+h*head;
                        validate(in);
                        std::memcpy(dst,in,head);
                        dst+=head;
                    }
                }
                size_t off=table_size()+pitch*((map[pos/page]*groups+h)*page+pos%page);
                require(write(off,rows.data(),rows.size()),"KV upload");
            }
            pos+=take;
        }
        used=src.used;
        poisoned=false;
    }

    // Caller passes packed [tokens,groups,heads_per_group,272] from GGML's
    // own quantizer. Submit receives request bytes, output size in floats,
    // and owns the read-only arena, stream and lifetime until completion.
private:
    template<class Submit>
    std::vector<float> attend_impl(unsigned start,unsigned tokens,const Bytes &q,
                                   unsigned max_tokens,Submit submit) {
        const size_t tasks=tokens*groups*pairs;
        require(!poisoned && ready && tokens && tokens<=max_tokens && start<=used && tokens<=used-start &&
                q.size()==tasks*2*head,"invalid request");
        Bytes request(64+tasks*pitch);
        uint32_t desc[]={start,tokens,groups,pairs,page,uint32_t(map.size())};
        std::memcpy(request.data(),desc,sizeof(desc));
        for(unsigned i=0;i<tasks;++i) {
            auto pair=q.data()+i*2*head;
            validate(pair); validate(pair+head);
            std::memcpy(request.data()+64+i*pitch,pair,2*head);
        }
        poisoned=true;
        auto out=submit(request,tasks*512);
        require(out.size()==tasks*512,"short output");
        for(float f:out) require(std::isfinite(f),"nonfinite result");
        poisoned=false;
        return out;
    }
public:
    template<class Submit>
    std::vector<float> attend(unsigned start,unsigned tokens,const Bytes &q,Submit submit) {
        return attend_impl(start,tokens,q,8,submit);
    }
    // This submitter must bind k2rt_paged_q8_query_tile and keep its output
    // private and read/write until completion. A failed submit poisons this cache.
    template<class Submit>
    std::vector<float> attend_query_tile(unsigned start,unsigned tokens,const Bytes &q,Submit submit) {
        return attend_impl(start,tokens,q,128,submit);
    }
};
} // namespace k2rt::paged_q8
