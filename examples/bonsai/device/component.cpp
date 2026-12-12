#include "../../../runtime/kv_cache/resident.hpp"
#include <fstream>
#include <cstring>

using namespace k2rt::kv;
using Bytes=std::vector<uint8_t>;
static Bytes load(const std::string &path,size_t n) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    require(f && size_t(f.tellg())==n,"fixture extent");
    f.seekg(0);
    Bytes data(n);
    f.read(reinterpret_cast<char*>(data.data()),n);
    require(bool(f),"fixture read");
    return data;
}
static void evaluate(const std::string &input,const std::string &output,int groups,int page_size) {
    constexpr size_t row=4*272;
    auto q=load(input+"/q.q8",8*24*272);
    auto k=load(input+"/k.q8",16*row);
    auto v=load(input+"/v.q8",16*row);
    auto bytes=load(input+"/cpu-pv.f32",8*24*256*4);
    std::vector<float> ref(bytes.size()/4);
    std::memcpy(ref.data(),bytes.data(),bytes.size());
    auto bad=q; bad[1]=0x7c;
    bool rejected=false;
    float scratch[256];
    try { Resident::unpack(bad.data(),scratch); } catch(const std::runtime_error &) { rejected=true; }
    require(rejected,"bad scale accepted");
    for(auto *arr:{&k,&v,&q}) for(size_t i=0;i<arr->size();i+=272)
        Resident::unpack(arr->data()+i,scratch);
    Table table(page_size,row,16);
    for(size_t p=0;p<16;p+=page_size)
        table.append(p,page_size,{{{k.data()+p*row,page_size*row,row},{v.data()+p*row,page_size*row,row}}});
    Resident card;
    card.open(output+"/resident.json");
    std::vector<float> results(8*groups*6*256);
    float max_delta=0;
    int issues=0;
    for(int group=0;group<groups;++group) {
        Bytes qq;
        for(int i=0;i<8;++i) {
            auto first=q.begin()+(i*24+group*6)*272;
            qq.insert(qq.end(),first,first+6*272);
        }
        auto y=card.attend(table,8,8,6,group,qq);
        for(int i=0;i<8;++i) for(int j=0;j<6*256;++j) {
            const float want=ref[(i*4+group)*6*256+j];
            const float got=results[(i*groups+group)*6*256+j]=y[i*6*256+j];
            const float delta=std::abs(want-got);
            if (!(delta<=0.0005f*(1+std::abs(want))) || !std::isfinite(want)) ++issues;
            max_delta=std::max(max_delta,delta);
        }
        if(issues) break;
    }
    card.finish();
    std::ofstream f(output+"/actual.f32",std::ios::binary);
    f.write(reinterpret_cast<const char*>(results.data()),results.size()*4);
    f.close();
    require(bool(f),"output write");
    std::printf("groups=%d page_size=%d checked=%zu max_abs=%.9g rejected=%d\n",
                groups,page_size,results.size(),max_delta,issues);
    require(!issues,"device differs from CPU Q8 oracle");
}
int main(int argc,char **argv) {
    try {
        require(argc==5,"usage: component captured_dir result_dir groups page_size");
        int groups=std::stoi(argv[3]),page_size=std::stoi(argv[4]);
        require((groups==1 || groups==4) && (page_size==8 || page_size==16),"contract");
        evaluate(argv[1],argv[2],groups,page_size);
    } catch(const std::exception &e) {
        std::fprintf(stderr,"KV_FAIL %s\n",e.what());
        return 1;
    }
}
