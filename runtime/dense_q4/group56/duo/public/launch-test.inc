// SPDX-License-Identifier: Apache-2.0
// Verify the exact host call with synthetic buffers. No device ISA emulation.
CommonQ4ActivationChunk CommonQ4ActivationLease::chunk(size_t i)const{return impl_->chunks.at(i);}
static size_t matmuls[2];
static const float* source56;
static const void* expect56[2][3];
static int pairLaunches=0,pairWaits=0;
void select(int id){assert(!id);}
static void common_invalidate(TestActivation& a){a.valid=false;++a.epoch;}
static void native_reserve(std::unique_ptr<TestBuffer>& p,int id,size_t n){
    assert(!id);p.reset(new TestBuffer);p->bytes.resize(n+256);
}
static int common_program(CommonQ4Workspace::Impl& s,int slot,const char* name,bool sd=false){
    assert(s.id==0);
    assert((slot==57 && !sd && !std::strcmp(name,"kunlun-m1-quant-q8")) ||
           (slot==59 && sd && !std::strcmp(name,"kunlun-q4-q8-gemv-gen")));
    return slot;
}
struct MockArg{uint64_t word;size_t bytes;};
template<class T> static MockArg native_arg(const T& t){
    MockArg x{0,sizeof t};static_assert(sizeof t<=8); std::memcpy(&x.word,&t,sizeof t);return x;
}
static void native_launch(int slot,std::initializer_list<MockArg> args,int lanes){
    auto arg=args.begin();
    if(slot==57){
        assert(args.size()==4 && lanes==16 && arg[3].word==2048);
        assert(arg[2].word==uintptr_t(source56));
        return;
    }
    assert(slot==59 && args.size()==14 && lanes==8);
    for(int i=0;i<14;i++)assert(arg[i].bytes==(i<11?8:4));
    assert(!arg[2].word && !arg[5].word && !arg[10].word && arg[6].word && arg[7].word);
    assert(arg[11].word==2 && arg[13].word==2048);
    int n=int(arg[12].word);
    assert(n==6144 || n==5632 || n==256);
    for(int i=0;i<2;i++){
        assert(arg[i].word==uintptr_t(expect56[i][0]) &&
               arg[3+i].word==uintptr_t(expect56[i][1]) &&
               arg[8+i].word==uintptr_t(expect56[i][2]));
        auto y=reinterpret_cast<float*>(arg[i].word);
        int tag=(n==256)+i;
        order+="GUD"[tag];
        for(int j=0;j<n;++j)y[j]=source56[(j*3+tag)%2048]*(tag+1)+0.125f;
    }
    ++pairLaunches;
}
static int xpu_wait(){++pairWaits;return 0;}
void check(int code){assert(!code);}
#include "duo56.inc"
