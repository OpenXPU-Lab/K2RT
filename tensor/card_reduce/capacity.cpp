#include "private.h"
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace card;
#ifdef K2RT_GRAPH_CLI
constexpr bool graph=true;
#else
constexpr bool graph=false;
#endif
int fill(const void*,u64 first,uint32_t nr,uint32_t nc,float *dst) {
    if(nr!=side || nc!=side || first+nr>128*side) return K2RT_INVALID;
    for(unsigned i=0;i<nr;i++) {
        unsigned row=first+i;
        for(unsigned j=0;j<nc;j++) {
            unsigned v=(2053*j+113*row)&4095;
            *dst++=float(1+v+(row>>12)+(v+(row&4095)>=4096));
        }
    }
    return 0;
}
int ready(void *user,const k2rt_reduce_receipt_v1 *r) {
    unsigned n=*static_cast<unsigned*>(user);
    if(r->plan.count!=2 || r->plan.payload_bytes!=n*2*payload ||
       r->plan.charged_bytes!=n*2*(unit+(graph?yb:0))) return K2RT_FAILED;
    for(unsigned i=0;i<2;i++) {
        if(r->owners[i].pd!=i || r->plan.shards[i].chunks!=n ||
           r->plan.shards[i].row0!=n*i*side || (n==64 &&
           r->plan.payload_bytes<=r->original.pds[i].total_bytes)) return K2RT_FAILED;
    }
    std::printf("READY %u %u %u\n",r->owners[0].pid,r->owners[1].pid,n);
    std::fflush(stdout);
    return std::getchar()=='G' && std::getchar()=='\n' ? 0 : K2RT_FAILED;
}
std::string hex(const uint8_t *d) {
    const char *a="0123456789abcdef";
    std::string s;
    for(int i=0;i<32;i++) {
        s+=a[d[i]>>4];
        s+=a[d[i]&15];
    }
    return s;
}
void save(unsigned stage,const k2rt_reduce_receipt_v1 &r,const std::vector<float> &y,
          const k2rt_reduce_edge_v1 *edges) {
    const auto &p=r.plan;
    std::ofstream out("y.bin",std::ios::binary),chunks("chunks.jsonl"),json("capacity.json");
    if(!y.empty()) out.write(reinterpret_cast<const char*>(y.data()),y.size()*4);
    out.close();
    uint8_t hash[32];
    sha(y.data(),y.size()*4,hash);
    for(unsigned i=0;i<p.payload_bytes/payload;i++) {
        const auto &t=r.tiles[i];
        chunks<<"{\"row0\":"<<t.row0<<",\"before\":\""<<hex(t.before)
              <<"\",\"after\":\""<<hex(t.after)<<"\",\"output\":\""<<hex(t.output)<<"\"";
        if(graph) {
            const auto &e=edges[i];
            chunks<<",\"mid\":\""<<hex(e.intermediate)<<"\",\"reduce_wait_ns\":"<<e.reduce_wait_ns
                  <<",\"scale_submit_ns\":"<<e.scale_submit_ns<<",\"scale_wait_ns\":"<<e.scale_wait_ns
                  <<",\"inter_node_h2d_bytes\":"<<e.inter_node_h2d_bytes
                  <<",\"inter_node_d2h_bytes\":"<<e.inter_node_d2h_bytes;
        }
        chunks<<"}\n";
    }
    chunks.close();
    json<<"{\"stage\":"<<stage<<",\"mode\":\""<<(stage==64?"auto":"split_m")
        <<"\",\"bdf\":\""<<p.bdf<<"\",\"ordinal\":"<<p.ordinal<<",\"generation\":"<<p.generation
        <<",\"go_ns\":"<<r.go_ns<<",\"rows\":"<<p.payload_bytes/(side*4)<<",\"columns\":"<<side
        <<",\"dtype\":\"float32\",\"axis\":1,\"payload_bytes\":"<<p.payload_bytes
        <<",\"charged_bytes\":"<<p.charged_bytes<<",\"y_sha256\":\""<<hex(hash)
        <<"\"";
    if(graph) json<<",\"nodes\":[\"reduce_sum\",\"scale\"],\"scale\":-0.5,\"bias\":17.0";
    json<<",\"owners\":[";
    for(unsigned i=0;i<p.count;i++) {
        const auto &o=r.owners[i];
        const auto &s=p.shards[i];
        const auto &d=r.original.pds[o.pd];
        json<<(i?",":"")<<"{\"pd\":"<<o.pd<<",\"pid\":"<<o.pid
            <<",\"row0\":"<<s.row0<<",\"rows\":"<<s.rows<<",\"chunks\":"<<s.chunks
            <<",\"chunk_bytes\":"<<s.chunk_bytes<<",\"charged_bytes\":"<<s.charged_bytes
            <<",\"total_bytes\":"<<d.total_bytes<<",\"free_bytes\":"<<d.free_bytes
            <<",\"admissible_bytes\":"<<r.admissible.pds[o.pd].free_bytes
            <<",\"page_bytes\":"<<o.page_bytes<<",\"total_pages\":"<<o.total_pages
            <<",\"initial_pages\":"<<o.initial_pages<<",\"resident_pages\":"<<o.resident_pages
            <<",\"allocations\":"<<o.allocations<<",\"frees\":"<<o.frees
            <<",\"h2d_bytes\":"<<o.h2d_bytes<<",\"d2h_bytes\":"<<o.d2h_bytes
            <<",\"guard_bytes_checked\":"<<o.guard_bytes_checked<<",\"launches\":"<<o.launches
            <<",\"filled_ns\":"<<o.filled_ns<<",\"first_submit_ns\":"<<o.first_submit_ns
            <<",\"last_wait_ns\":"<<o.last_wait_ns<<",\"checked_ns\":"<<o.checked_ns<<"}";
    }
    json<<"]}\n";
    json.close();
    require(out.good() && chunks.good() && json.good(),"save evidence");
}
}
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    unsigned stage=99;
    for(unsigned k:{0,1,8,32,64}) if(std::to_string(k)==argv[1]) stage=k;
    if(stage==99) return 2;
    unsigned n=stage?stage:1;
    unsigned mode=stage==64?K2RT_CARD_AUTO:K2RT_CARD_SPLIT_M;
    k2rt_reduce_request_v1 q{0,mode,stage==0,0,2*n*side,fill,nullptr,ready,&n};
    k2rt_reduce_graph_receipt_v1 extended{};
    auto &receipt=extended.result;
    std::vector<float> y(stage?q.rows:0);
#ifdef K2RT_GRAPH_CLI
    k2rt_reduce_graph_api_v1 api{};
    k2rt_request negotiation{1,0,0,0,sizeof api};
    uint32_t written=0;
    if(k2rt_reduce_graph_get_api(&negotiation,&api,&written) ||
       written!=sizeof api || api.major!=1 || api.minor || !api.run) return 3;
    k2rt_reduce_graph_request_v1 g{q,4096,K2RT_REDUCE_GRAPH_F32,2,1,
        {K2RT_REDUCE_GRAPH_SUM,K2RT_REDUCE_GRAPH_SCALE},-0.5f,17.0f};
    if(api.run(&g,stage?y.data():nullptr,y.size()*4,&extended)) return 4;
#else
    k2rt_card_reduce_api_v1 api{};
    k2rt_request negotiation{1,0,0,0,sizeof api};
    uint32_t written=0;
    if(k2rt_card_reduce_get_api(&negotiation,&api,&written) ||
       written!=sizeof api || api.major!=1 || api.minor || !api.reduce) return 3;
    if(api.reduce(&q,stage?y.data():nullptr,y.size()*4,&receipt)) return 4;
#endif
    // Each row permutes 1..4096, then adds exactly its global row index.
    for(unsigned i=0;i<y.size();i++) {
        float sum=float(8390656+i);
        if(y[i]!=(graph?17.0f-sum/2:sum)) {
            std::fprintf(stderr,"sum mismatch row=%u actual=%f\n",i,y[i]);
            return 5;
        }
    }
    try { save(stage,receipt,y,extended.edges); } catch(...) { return 6; }
    std::puts("PASS");
}
