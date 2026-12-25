#include "pipeline.h"
#include "host.h"
#include "../../tensor/card_reduce/private.h"
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
extern "C" unsigned char *SHA256(const unsigned char *,size_t,unsigned char *);

namespace {
using namespace card;
using Sample=k2rt_stage_sample_v1;
static_assert(sizeof(Sample)==144);
int fill(const void *src,u64 first,uint32_t nr,uint32_t nc,float *dst) {
    if(nr!=side || nc!=side) return K2RT_INVALID;
    first+=*static_cast<const unsigned*>(src)*side;
    for(unsigned i=0;i<nr;i++) {
        unsigned row=first+i;
        for(unsigned j=0;j<nc;j++) {
            unsigned v=(2053*j+113*row)&4095;
            *dst++=float(1+v+(row>>12)+(v+(row&4095)>=4096));
        }
    }
    return 0;
}
int gate(void *,const k2rt_stage_state_v1 *s) {
    std::printf("READY %u %u %u\n",s->owners[0].pid,s->owners[1].pid,s->tiles);
    std::fflush(stdout);
    return std::getchar()=='G' && std::getchar()=='\n'?0:K2RT_FAILED;
}
std::string hex(const uint8_t *data) {
    const char *alphabet="0123456789abcdef";
    std::string out;
    for(unsigned i=0;i<32;i++) {
        out+=alphabet[data[i]>>4];
        out+=alphabet[data[i]&15];
    }
    return out;
}
std::string seal(const Sample &v) {
    uint8_t digest[32];
    require(SHA256(reinterpret_cast<const uint8_t*>(&v),sizeof v,digest)==digest,"seal");
    return hex(digest);
}
bool load(const char *dir,Sample &v) {
    std::ifstream f(std::string(dir)+"/calibration.bin",std::ios::binary);
    std::string digest(64,' ');
    f.read(reinterpret_cast<char*>(&v),sizeof v);
    f.read(digest.data(),64);
    return f.good() && f.peek()==EOF && seal(v)==digest;
}
#define NUMBER(o,k) <<",\"" #k "\":"<<(o).k
#define HASH(o,k) <<",\"" #k "\":\""<<hex((o).k)<<"\""
void save(unsigned stage,const std::string &requested,unsigned offset,
          const k2rt_stage_receipt_v1 &r,const std::vector<float> &y,unsigned count) {
    const auto &s=r.state;
    const auto &v=r.sample;
    std::ofstream out("y.bin",std::ios::binary),rows("tiles.jsonl"),json("pipeline.json");
    if(!y.empty()) out.write(reinterpret_cast<const char*>(y.data()),y.size()*4);
    out.close();
    const auto host=pipeline::inspect_host("0000:01:00.0");
    if(stage) require(!std::memcmp(host.digest,v.profile,32),"changed host profile");
    if(stage && host.available) {
        std::ofstream f("calibration.bin",std::ios::binary);
        f.write(reinterpret_cast<const char*>(&v),sizeof v);
        f<<seal(v);
        f.close();
        require(f.good(),"sample file");
    }
    json<<"{\"stage\":"<<stage<<",\"requested\":\""<<requested<<"\",\"offset\":"<<offset
        <<",\"sample_count\":"<<count<<",\"bdf\":\"0000:01:00.0\",\"ordinal\":0"
        <<",\"dtype\":\"float32\",\"shape\":["<<side*s.tiles<<",4096],\"axis\":1"
        <<",\"nodes\":[\"reduce_sum\",\"scale\"],\"scale\":-0.5,\"bias\":17.0"
        <<",\"route\":\""<<(s.mode==K2RT_STAGE_PIPE?"host":"resident")<<"\""
        <<",\"host\":{\"kind\":\""<<host.kind<<"\",\"available\":"<<(host.available?"true":"false")
        <<",\"build\":\""<<host.build<<"\",\"bdf\":\""<<host.bdf<<"\",\"boot_id\":\""<<host.boot_id
        <<"\",\"driver\":\""<<host.driver<<"\",\"rust\":\""<<host.rust<<"\",\"xre\":\""<<host.xre
        <<"\",\"xdnn\":\""<<host.xdnn<<"\"}"
        NUMBER(s,mode) NUMBER(s,tiles) NUMBER(s,audit) NUMBER(s,calibrated)
        NUMBER(s,generation) NUMBER(s,go_ns) NUMBER(s,gathered_ns)
        HASH(v,profile) HASH(v,inputs) HASH(v,outputs) <<",\"owners\":[";
    for(unsigned i=0;i<2;i++) {
        const auto &o=s.owners[i];
        json<<(i?",":"")<<"{\"pd\":"<<o.pd NUMBER(o,pid) NUMBER(o,allocations) NUMBER(o,frees)
            NUMBER(o,page_bytes) NUMBER(o,total_pages) NUMBER(o,initial_pages) NUMBER(o,resident_pages)
            NUMBER(o,h2d_bytes) NUMBER(o,d2h_bytes) NUMBER(o,guard_bytes_checked) NUMBER(o,launches)
            NUMBER(o,filled_ns) NUMBER(o,first_submit_ns) NUMBER(o,last_wait_ns) NUMBER(o,checked_ns) <<"}";
    }
    json<<"]}\n";
    json.close();
    for(unsigned i=0;i<s.tiles;i++) {
        const auto &t=r.items[i];
        rows<<"{\"tile\":"<<t.tile NUMBER(t,producer) NUMBER(t,consumer) NUMBER(t,slot)
            NUMBER(t,submit_ns) NUMBER(t,reduce_wait_ns) NUMBER(t,downloaded_ns)
            NUMBER(t,forwarded_ns) NUMBER(t,uploaded_ns) NUMBER(t,scale_submit_ns)
            NUMBER(t,scale_wait_ns) NUMBER(t,read_ns) NUMBER(t,delivered_ns)
            NUMBER(t,edge_d2h) NUMBER(t,edge_h2d)
            HASH(t,before) HASH(t,after) HASH(t,intermediate) HASH(t,output)<<"}\n";
    }
    rows.close();
    require(out.good() && rows.good() && json.good(),"write evidence");
}
}
int main(int argc,char **argv) {
    if(argc!=3 && argc!=7) return 2;
    unsigned stage=99;
    for(unsigned k : {0,2,5,8}) if(std::to_string(k)==argv[1]) stage=k;
    std::string name=argv[2];
    unsigned mode=name=="auto"?0:name=="local"?1:name=="pipe"?2:3;
    if(stage==99 || mode>2 || (argc==7 && (mode || !stage))) return 2;
    unsigned offset=mode?0:8,n=std::max(2u,stage);
    k2rt_stage_request_v1 q{};
    q.rank=2;
    q.mode=mode;
    q.graph={{0,0,stage==0,0,n*side,fill,&offset,nullptr,nullptr},4096,K2RT_REDUCE_GRAPH_F32,
             2,1,{K2RT_REDUCE_GRAPH_SUM,K2RT_REDUCE_GRAPH_SCALE},-0.5f,17.f};
    q.gate=gate;
    Sample samples[4]{};
    if(argc==7) {
        for(unsigned i=0;i<4;i++) if(!load(argv[i+3],samples[i])) return 3;
        q.samples=samples;
        q.sample_count=4;
    }
    k2rt_stage_api_v1 api{};
    k2rt_request r{1,0,0,0,sizeof api};
    uint32_t written=0;
    if(k2rt_stage_get_api(&r,&api,&written) || written!=sizeof api || api.major!=1 ||
       api.minor || api.bytes!=written || !api.run) return 3;
    std::vector<float> y(stage*side);
    k2rt_stage_receipt_v1 receipt{};
    if(api.run(&q,stage?y.data():nullptr,y.size()*4,&receipt)) return 4;
    for(unsigned i=0;i<y.size();i++) {
        if(y[i]!=17.f-float(8390656+offset*side+i)/2) return 5;
    }
    try { save(stage,name,offset,receipt,y,q.sample_count); }
    catch(...) { return 6; }
    std::puts("PASS");
}
