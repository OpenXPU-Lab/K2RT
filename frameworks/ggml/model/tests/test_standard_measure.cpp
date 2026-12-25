// SPDX-License-Identifier: Apache-2.0
// Use the pinned upstream declarations, without linking a provider or using a model.
#define K2RT_HOT_TEACHER 1
#include "../standard.hpp"
#include <cassert>
#include <cstdio>
#ifdef NDEBUG
#error Keep assertions enabled
#endif

enum Fault { good, dirty, stale, submit, position, missing, nonfinite, mismatch, multiple, tiny,
             stalled, mask, ignores_data, stalled_reset };
struct llama_memory_i {
    int cursor=0, clears=0, data_clears=0, synchronizations=0;
    std::array<bool,6> physical_suffix{};
    bool checked_empty_min=false, checked_empty_max=false;
    Fault fault=good;
};
struct llama_context {
    mutable llama_memory_i memory;
    int prefix=17,capacity=256,batch=256,submits=0,reads=0,rows=0;
    float scores[3]{};
};
struct llama_batch_ext {
    llama_context *ctx;
    int rows=0,selected=0;
};
extern "C" {
uint32_t llama_n_ctx(const llama_context *c){return c->capacity;}
uint32_t llama_n_ctx_seq(const llama_context *c){return c->capacity;}
uint32_t llama_n_seq_max(const llama_context *){return 1;}
uint32_t llama_n_batch(const llama_context *c){return c->batch;}
uint32_t llama_n_ubatch(const llama_context *c){return c->batch;}
llama_memory_t llama_get_memory(const llama_context *c){return &c->memory;}
llama_pos llama_memory_seq_pos_min(llama_memory_t m,llama_seq_id seq){
    assert(seq==0);
    if(m->clears && !m->cursor)m->checked_empty_min=true;
    return m->cursor ? 0 : -1;
}
llama_pos llama_memory_seq_pos_max(llama_memory_t m,llama_seq_id seq){
    assert(seq==0);
    if(m->clears && !m->cursor)m->checked_empty_max=true;
    return m->cursor-1;
}
void llama_synchronize(llama_context *c){++c->memory.synchronizations;}
void llama_memory_clear(llama_memory_t m,bool data){
    assert(m->cursor && m->synchronizations==8+9*m->clears);
    ++m->clears;
    m->data_clears+=data;
    if(data && m->fault!=ignores_data)m->physical_suffix.fill(false);
    m->checked_empty_min=m->checked_empty_max=false;
    if(m->fault!=stale)m->cursor=0;
}
llama_batch_ext *llama_batch_ext_init(llama_context *c){return new llama_batch_ext{c};}
void llama_batch_ext_free(llama_batch_ext *b){delete b;}
void llama_batch_ext_clear(llama_batch_ext *b){b->rows=b->selected=0;}
int32_t llama_batch_ext_add_token(llama_batch_ext *b,llama_seq_id seq,llama_token id){
    assert(!seq && id==(b->ctx->memory.cursor+b->rows)%3);
    return b->rows++;
}
bool llama_batch_ext_set_pos(llama_batch_ext *b,int32_t j,const llama_pos *pos){
    return j==b->rows-1 && *pos==b->ctx->memory.cursor+j;
}
bool llama_batch_ext_set_output_logits(llama_batch_ext *b,int32_t j,bool output){
    const auto &m=b->ctx->memory;
    assert(output==(j==(m.cursor?0:b->ctx->prefix-1)));
    b->selected+=output;
    return !(m.clears && m.fault==mask);
}
int32_t llama_process(llama_context *c,enum llama_process_type type,llama_batch_ext *b){
    auto &m=c->memory;
    assert(type==LLAMA_PROCESS_TYPE_DECODE && b->ctx==c && b->selected==1);
    assert(b->rows==(m.cursor ? 1 : c->prefix));
    ++c->submits;
    if(m.clears && m.fault==submit)return 1;
    if(m.cursor>=c->prefix)m.physical_suffix.at(m.cursor-c->prefix)=true;
    c->rows=b->rows;
    m.cursor+=b->rows;
    if(m.clears && m.fault==position)++m.cursor;
    return 0;
}
float *llama_get_logits_ith(llama_context *c,int32_t j){
    const auto &m=c->memory;
    assert(j==c->rows-1 && m.synchronizations==c->submits+2*m.clears);
    ++c->reads;
    if(m.clears && m.fault==missing)return nullptr;
    // The same borrowed row is overwritten every time. Change a non-winning word.
    c->scores[0]=float(m.cursor);
    c->scores[1]=m.clears && m.fault==nonfinite ? NAN : 1.0f;
    c->scores[2]=m.clears && m.fault==mismatch && m.cursor==c->prefix+2 ? -0.0f : 0.0f;
    if(m.cursor==c->prefix)
        c->scores[2]=float(std::count(m.physical_suffix.begin(),m.physical_suffix.end(),true));
    if(m.clears && m.fault==tiny && m.cursor==c->prefix+2)c->scores[2]=0x1p-27f;
    if(m.clears==2 && m.fault==multiple){
        if(m.cursor==c->prefix){c->scores[1]+=2.0f;c->scores[2]=-0.0f;}
        if(m.cursor==c->prefix+6)c->scores[2]=-3.0f;
    }
    return c->scores;
}
} // extern C

using namespace k2rt::ggml_model;

template<class F> void reject(F fn){
    try{fn();}catch(const std::runtime_error&){return;}
    assert(false);
}
static void run(int prefix,int repeats,Fault fault){
    llama_context c;
    c.prefix=prefix;
    if(prefix!=17){c.capacity=1024;c.batch=512;}
    c.memory.fault=fault;
    if(fault==dirty)c.memory.cursor=1;
    const Request req{c.capacity,c.batch,prefix,prefix,"last"};
    std::vector<llama_token> ids;
    for(int i=0;i<prefix+6;++i)ids.push_back(i%3);
    int ticks=0;
    const auto now=[&]()->uint64_t{
        const int step=ticks%5,pass=ticks/5+1;
        assert(c.memory.clears==(step==0 ? pass-1 : pass));
        assert(c.memory.data_clears==c.memory.clears);
        assert(c.memory.cursor==(step==0 || step==4 ? prefix+6 : step==3 ? prefix : 0));
        assert(c.reads==pass*7+(step==4 ? 7 : step==3 ? 1 : 0));
        const int expected_syncs=7+9*(pass-1)+(step==0 ? 0 : step==3 ? 3 : step==4 ? 9 : 2);
        assert(c.memory.synchronizations==expected_syncs);
        if(step==1)assert(c.memory.checked_empty_min && c.memory.checked_empty_max);
        ++ticks;
        constexpr uint64_t offsets[]{0,5,7,8,11};
        if(fault==stalled_reset && step==1)return 1000*pass;
        return 1000*pass+(fault==stalled && step>=2 ? 7 : offsets[step]);
    };
    auto invoke=[&]{return measure(&c,ids,req,3,repeats,now);};
    if(fault!=good){
        if(fault==mismatch || fault==multiple || fault==tiny || fault==ignores_data){
            bool rejected=false;
            try{invoke();}catch(const std::runtime_error &error){
                const std::string message=error.what();
                if(fault==multiple){
                    assert(message=="teacher replay trial=2 row=0 position=16 words=3 rows=2 max_abs=3");
                }else if(fault==ignores_data){
                    assert(message=="teacher replay trial=1 row=0 position=16 words=1 rows=1 max_abs=6");
                }else{
                    const std::string start="teacher replay trial=1 row=2 position=18 words=1 rows=1 max_abs=";
                    assert(message.compare(0,start.size(),start)==0);
                    if(fault==mismatch)assert(message.substr(start.size())=="0");
                    else{
                        double magnitude=0;
                        const char *end=message.data()+message.size();
                        const auto parsed=std::from_chars(message.data()+start.size(),end,magnitude);
                        assert(parsed.ec==std::errc{} && parsed.ptr==end && magnitude==0x1p-27);
                    }
                }
                rejected=true;
            }
            assert(rejected);
        }else reject(invoke);
        assert(c.memory.clears==(fault==dirty ? 0 : fault==multiple ? 2 : 1));
        if(fault==stalled || fault==mismatch || fault==tiny || fault==ignores_data)
            assert(c.submits==14 && ticks==5);
        else if(fault==multiple)assert(c.submits==21 && ticks==10);
        else if(fault==stalled_reset)assert(c.submits==7 && ticks==2);
        else assert(c.submits==(fault==dirty ? 0 : fault==stale || fault==mask ? 7 : 8));
        return;
    }
    auto result=invoke();
    assert(c.reads==7*(repeats+1) && c.reads==c.submits && ticks==5*repeats);
    assert(result.ns.size()==size_t(repeats) && result.scores.size()==21);
    assert(result.reset_ns==std::vector<uint64_t>(repeats,5));
    for(auto pair:result.ns)assert(pair[0]==1 && pair[1]==3);
    for(int i=0;i<7;++i){
        const std::array<int,4> call{i ? prefix+i-1 : 0,i ? 1 : prefix,i ? 0 : prefix-1,i+1};
        assert(result.calls[i]==call && result.scores[3*i]==float(prefix+i));
    }
}

int main(){
    for(int p:{17,128,512})for(int repeats:{1,3,32})run(p,repeats,good);
    for(auto fault:{dirty,stale,submit,position,missing,nonfinite,mismatch,multiple,tiny,stalled,
                    mask,ignores_data,stalled_reset})
        run(17,3,fault);
    const Request p{256,256,17,17,"last"};
    for(int count:{0,33})reject([&]{teacher_request(p,23,3,count);});
    for(int tokens:{22,24})reject([&]{teacher_request(p,tokens,3,1);});
    for(auto q:{Request{512,256,17,17,"last"},Request{256,256,16,17,"last"},
                Request{256,256,17,17,"all"},Request{256,256,18,18,"last"}})
        reject([&]{teacher_request(q,q.prefix+6,3,1);});
    std::puts("PASS plain GGML teacher mock: 9 trajectories, 13 failures, 8 request rejections");
}
