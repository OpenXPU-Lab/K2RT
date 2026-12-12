#include "kv.hpp"
#include <algorithm>
#include <string>
#include <utility>

namespace k2rt::bf16_gqa {
namespace {
void require(bool condition,k2rt_status status,const char *operation) {
    if(!condition)throw Error(status,operation);
}

void check(k2rt_status status,const char *operation) {
    if(status)throw Error(status,operation);
}

bool usable(const k2rt_state_v1& state) {
    return state.pd<2 && state.generation && state.stream && !state.failed &&
           !state.consumed && state.channel==K2RT_IDLE;
}

bool supported(Shape s) {
    return ((s.query_heads==16 && s.kv_heads==8) || (s.query_heads==28 && s.kv_heads==4)) &&
           s.page_tokens && s.page_tokens<=256 && s.capacity_tokens;
}
} // namespace

Error::Error(k2rt_status rc,const char *operation)
    : std::runtime_error(std::string("BF16 KV ")+operation+" status="+std::to_string(rc)),status(rc) {}

Arena::Arena(const k2rt_buffer_api_v1& table,k2rt_context *context,uint64_t capacity)
    : api(table),owner(context),bytes(capacity) {
    const uint16_t endian=1;
    require(*reinterpret_cast<const unsigned char*>(&endian)==1,K2RT_UNSUPPORTED,"little-endian BF16");
    require(owner && bytes && !(bytes%64) && bytes<=SIZE_MAX,K2RT_INVALID,"invalid arena extent");
    require(api.major==1 && !api.minor && api.bytes==sizeof(api) && !api.reserved &&
            api.alloc && api.query && api.view && api.upload && api.release,K2RT_VERSION,"buffer API table");
    check(api.query(owner,&identity),"get owner identity");
    require(usable(identity),K2RT_OWNER,"owner unavailable");
    check(api.alloc(owner,bytes,&alloc_id),"allocate arena");
    require(alloc_id!=0,K2RT_FAILED,"allocation returned empty id");
}

void Arena::ready() const {
    require(alloc_id!=0,K2RT_INVALID,"arena closed");
    require(!failed,K2RT_FAILED,"arena poisoned after upload");
    k2rt_state_v1 current{};
    check(api.query(owner,&current),"query arena owner");
    require(usable(current) && current.pd==identity.pd && current.stream==identity.stream &&
            current.generation==identity.generation,K2RT_OWNER,"owner identity changed");
}

const Arena::State& Arena::state(Sequence sequence) const {
    require(alloc_id && sequence.buffer==alloc_id && sequence.index<sequences.size(),
            K2RT_INVALID,"foreign or closed sequence");
    return sequences[sequence.index];
}

Sequence Arena::add(Shape geometry,std::vector<uint32_t> pages) {
    ready();
    require(supported(geometry),K2RT_UNSUPPORTED,"unsupported head or page geometry");
    const uint64_t page_count=(geometry.capacity_tokens-1)/geometry.page_tokens+1;
    const uint64_t stride=uint64_t(geometry.kv_heads)*head_dim*sizeof(uint16_t);
    const uint64_t plane=uint64_t(geometry.page_tokens)*stride;
    require(page_count<=UINT32_MAX && pages.size()==page_count,K2RT_INVALID,"wrong page table extent");
    require(page_count<=(bytes-next_offset)/(2*plane),K2RT_NOMEM,"arena exhausted");
    std::vector<bool> seen(pages.size());
    for(uint32_t page:pages) {
        require(page<page_count && !seen[page],K2RT_INVALID,"invalid physical page permutation");
        seen[page]=true;
    }
    sequences.push_back(State{geometry,next_offset,stride,plane,0,std::move(pages)});
    next_offset+=page_count*2*plane;
    return Sequence{alloc_id,sequences.size()-1};
}

PageView Arena::span(const State& s,uint64_t first,uint64_t count) const {
    const uint64_t logical=first/s.shape.page_tokens, slot=first%s.shape.page_tokens;
    const uint64_t base=s.offset+2*s.plane_bytes*s.pages.at(logical)+slot*s.row_bytes;
    PageView view{alloc_id,identity.generation,identity.stream,first,count,s.row_bytes,identity.pd,
                  {0,base,count*s.row_bytes},{0,base+s.plane_bytes,count*s.row_bytes}};
    for(ByteView *region:{&view.key,&view.value}) {
        check(api.view(owner,alloc_id,region->offset,region->bytes,&region->address),"checked page view");
        require(region->address && !(region->address%64),K2RT_OWNER,"unaligned borrowed address");
    }
    require(view.key.address<=UINT64_MAX-s.plane_bytes &&
            view.value.address==view.key.address+s.plane_bytes,K2RT_OWNER,"noncontiguous page planes");
    return view;
}

void Arena::append(Sequence seq,uint64_t start,uint64_t tokens,Words key,Words value) {
    ready();
    const auto& s=state(seq);
    require(tokens && start==s.committed && tokens<=s.shape.capacity_tokens-start,
            K2RT_INVALID,"nonconsecutive or oversized append");
    const uint64_t words_per_row=s.row_bytes/sizeof(uint16_t);
    require(tokens<=SIZE_MAX/s.row_bytes && key.data && value.data &&
            key.count==tokens*words_per_row && value.count==key.count,K2RT_INVALID,"invalid BF16 source extent");
    const uint64_t end=start+tokens;
    std::vector<PageView> ranges;
    for(uint64_t first=start;first<end;) {
        const uint64_t rows=std::min(end-first,s.shape.page_tokens-first%s.shape.page_tokens);
        ranges.push_back(span(s,first,rows));
        first+=rows;
    }
    for(const auto& range:ranges) {
        const size_t i=(range.first_token-start)*words_per_row;
        const k2rt_status k=api.upload(owner,alloc_id,range.key.offset,key.data+i,range.key.bytes);
        const k2rt_status v=k?0:api.upload(owner,alloc_id,range.value.offset,value.data+i,range.value.bytes);
        if(k || v) {
            failed=true;
            check(k?k:v,k?"upload key":"upload value");
        }
    }
    sequences[seq.index].committed=end;
}

PageView Arena::page(Sequence seq,uint64_t logical_page) const {
    ready();
    const auto& s=state(seq);
    require(s.committed && logical_page<=(s.committed-1)/s.shape.page_tokens,
            K2RT_INVALID,"uncommitted page");
    const uint64_t first=logical_page*s.shape.page_tokens;
    return span(s,first,std::min(s.committed-first,uint64_t(s.shape.page_tokens)));
}

uint64_t Arena::committed(Sequence seq) const {
    return state(seq).committed;
}

k2rt_status Arena::close() noexcept {
    return alloc_id?api.release(owner,&alloc_id):K2RT_OK;
}
} // namespace k2rt::bf16_gqa
